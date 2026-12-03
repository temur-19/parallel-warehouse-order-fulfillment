import os
import unittest
from unittest.mock import patch

import httpx
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import app.main as main
from app.database import Base, get_db
from app.models import Cards, FraudResult, Transaction, TransactionReview, User
from app.schemas import TransactionCreate
from app.security import create_access_token


class TransactionReviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.environment = patch.dict(
            os.environ,
            {
                "ADMIN_USERNAME": "review-admin",
                "ADMIN_PASSWORD": "safe-test-password-123",
                "JWT_SECRET_KEY": "test-signing-key-that-is-at-least-32-bytes",
            },
        )
        self.environment.start()
        self.engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with self.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        self.session_factory = async_sessionmaker(
            self.engine, expire_on_commit=False
        )

        async with self.session_factory() as session:
            self.sender = User(
                phone="+998901234567",
                first_name="Ali",
                last_name="Valiyev",
                password="hash",
            )
            recipient = User(
                phone="+998909876543",
                first_name="Vali",
                last_name="Karimov",
                password="hash",
            )
            session.add_all((self.sender, recipient))
            await session.flush()
            self.sender_card = Cards(
                user_id=self.sender.id,
                pan_masked="9860000000000001",
                balance=100_000,
                is_active=True,
            )
            self.recipient_card = Cards(
                user_id=recipient.id,
                pan_masked="9860000000000002",
                balance=1_000,
                is_active=True,
            )
            session.add_all((self.sender_card, self.recipient_card))
            await session.flush()
            self.transaction = Transaction(
                sender_id=self.sender.id,
                receiver_id=recipient.id,
                amount=10_000,
                sender_card_number=self.sender_card.id,
                receiver_card_number=self.recipient_card.id,
                currency="UZS",
                country="Uzbekistan",
                city="Tashkent",
                transaction_status="Pending Review",
                transactions_last_10_min=2,
                is_new_device=True,
            )
            self.insufficient_transaction = Transaction(
                sender_id=self.sender.id,
                receiver_id=recipient.id,
                amount=95_000,
                sender_card_number=self.sender_card.id,
                receiver_card_number=self.recipient_card.id,
                currency="UZS",
                country="Uzbekistan",
                city="Tashkent",
                transaction_status="Pending Review",
            )
            session.add_all((self.transaction, self.insufficient_transaction))
            await session.flush()
            self.transaction_id = self.transaction.id
            self.insufficient_transaction_id = self.insufficient_transaction.id
            session.add_all(
                (
                    FraudResult(
                        transaction_id=self.transaction_id,
                        risk_score=0.9,
                        status="fraud",
                        reasons='[{"feature":"Yangi qurilma","description":"Yangi qurilma"}]',
                    ),
                    FraudResult(
                        transaction_id=self.insufficient_transaction_id,
                        risk_score=0.9,
                        status="fraud",
                        reasons="[]",
                    ),
                )
            )
            await session.commit()

        async def override_db():
            async with self.session_factory() as session:
                yield session

        self.original_db_override = main.app.dependency_overrides.get(get_db)
        main.app.dependency_overrides[get_db] = override_db
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app),
            base_url="http://test",
        )
        login = await self.client.post(
            "/admin/login/",
            json={
                "username": "review-admin",
                "password": "safe-test-password-123",
            },
        )
        self.assertEqual(login.status_code, 200)
        self.admin_headers = {
            "Authorization": f"Bearer {login.json()['access_token']}"
        }

    async def asyncTearDown(self):
        await self.client.aclose()
        if self.original_db_override is None:
            main.app.dependency_overrides.pop(get_db, None)
        else:
            main.app.dependency_overrides[get_db] = self.original_db_override
        await self.engine.dispose()
        self.environment.stop()

    async def test_admin_auth_is_required_and_separate_from_user_auth(self):
        admin_page = await self.client.get("/admin/")
        missing_auth = await self.client.get("/admin/reviews/")
        invalid_login = await self.client.post(
            "/admin/login/",
            json={"username": "review-admin", "password": "wrong-password"},
        )
        user_token = create_access_token(self.sender)
        regular_user = await self.client.get(
            "/admin/reviews/",
            headers={"Authorization": f"Bearer {user_token}"},
        )

        self.assertEqual(admin_page.status_code, 200)
        self.assertIn("Flowline | Admin panel", admin_page.text)
        self.assertEqual(missing_auth.status_code, 401)
        self.assertEqual(invalid_login.status_code, 401)
        self.assertEqual(regular_user.status_code, 401)

    async def test_admin_password_must_be_configured_strongly(self):
        with patch.dict(os.environ, {"ADMIN_PASSWORD": "short"}):
            response = await self.client.post(
                "/admin/login/",
                json={
                    "username": "review-admin",
                    "password": "short",
                },
            )

        self.assertEqual(response.status_code, 503)

    async def test_admin_can_list_pending_reviews_with_review_details(self):
        response = await self.client.get(
            "/admin/reviews/", headers=self.admin_headers
        )

        self.assertEqual(response.status_code, 200)
        reviews = response.json()["reviews"]
        self.assertEqual(len(reviews), 2)
        review = next(row for row in reviews if row["id"] == self.transaction_id)
        self.assertEqual(review["sender_phone"], "+998901234567")
        self.assertEqual(review["sender_card_last4"], "0001")
        self.assertEqual(review["recipient_card_last4"], "0002")
        self.assertEqual(review["transactions_last_10_min"], 2)
        self.assertEqual(review["reasons"][0]["feature"], "Yangi qurilma")

    async def test_approval_is_once_and_never_overdraws(self):
        first = await self.client.post(
            f"/admin/reviews/{self.transaction_id}/approve/",
            headers=self.admin_headers,
        )
        replay = await self.client.post(
            f"/admin/reviews/{self.transaction_id}/approve/",
            headers=self.admin_headers,
        )
        insufficient = await self.client.post(
            f"/admin/reviews/{self.insufficient_transaction_id}/approve/",
            headers=self.admin_headers,
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(replay.status_code, 409)
        self.assertEqual(insufficient.status_code, 409)
        async with self.session_factory() as session:
            sender_balance = await session.scalar(
                select(Cards.balance).where(Cards.id == self.sender_card.id)
            )
            recipient_balance = await session.scalar(
                select(Cards.balance).where(
                    Cards.id == self.recipient_card.id
                )
            )
            approved = await session.get(Transaction, self.transaction_id)
            still_pending = await session.get(
                Transaction, self.insufficient_transaction_id
            )
            reviews = list(
                (await session.scalars(select(TransactionReview))).all()
            )

        self.assertEqual(sender_balance, 90_000)
        self.assertEqual(recipient_balance, 11_000)
        self.assertEqual(approved.transaction_status, "COMPLETED")
        self.assertEqual(still_pending.transaction_status, "Pending Review")
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0].reviewer_username, "review-admin")

    async def test_rejection_does_not_move_balances(self):
        response = await self.client.post(
            f"/admin/reviews/{self.transaction_id}/reject/",
            headers=self.admin_headers,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["transaction_status"], "REJECTED")
        async with self.session_factory() as session:
            sender_balance = await session.scalar(
                select(Cards.balance).where(Cards.id == self.sender_card.id)
            )
            recipient_balance = await session.scalar(
                select(Cards.balance).where(
                    Cards.id == self.recipient_card.id
                )
            )
            transaction = await session.get(Transaction, self.transaction_id)
            review = await session.scalar(select(TransactionReview))

        self.assertEqual(sender_balance, 100_000)
        self.assertEqual(recipient_balance, 1_000)
        self.assertEqual(transaction.transaction_status, "REJECTED")
        self.assertEqual(review.decision, "rejected")

    def test_clients_cannot_supply_server_derived_risk_signals(self):
        with self.assertRaises(ValidationError):
            TransactionCreate.model_validate(
                {
                    "sender_card_id": 1,
                    "receiver_card_number": "9860000000000002",
                    "amount": 1_000,
                    "country": "Uzbekistan",
                    "city": "Tashkent",
                    "transactions_last_10_min": 1000,
                    "is_new_device": False,
                    "step": 1,
                    "type": "CASH_OUT",
                    "isFlaggedFraud": 1,
                }
            )


if __name__ == "__main__":
    unittest.main()
