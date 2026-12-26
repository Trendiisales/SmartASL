"""Where phones' call-alert sign-ups are kept.

By default they live in memory, which suits a laptop. With PUSH_STORE=firestore
(set by scripts/deploy-cloudrun.sh) they live in Firestore, because Cloud Run
shuts the server down when idle and would otherwise forget everyone.

There is one record per device, so a person can be alerted on several devices,
and signing up again under a new name moves the device to that name.
"""
import hashlib
import os

_COLLECTION = "smartasl_push_devices"


def _device_id(subscription: dict) -> str:
    return hashlib.sha256(subscription["endpoint"].encode()).hexdigest()


class MemoryStore:
    def __init__(self):
        self._devices: dict[str, dict] = {}

    def save(self, user: str, subscription: dict) -> None:
        self._devices[_device_id(subscription)] = {"user": user, "subscription": subscription}

    def find(self, user: str) -> list[dict]:
        return [d["subscription"] for d in list(self._devices.values()) if d["user"] == user]

    def remove(self, subscription: dict) -> None:
        self._devices.pop(_device_id(subscription), None)


class FirestoreStore:
    def __init__(self):
        from google.cloud import firestore

        self._firestore = firestore
        self._devices = firestore.Client().collection(_COLLECTION)

    def save(self, user: str, subscription: dict) -> None:
        self._devices.document(_device_id(subscription)).set(
            {"user": user, "subscription": subscription, "updated": self._firestore.SERVER_TIMESTAMP},
            timeout=10,
        )

    def find(self, user: str) -> list[dict]:
        query = self._devices.where(filter=self._firestore.FieldFilter("user", "==", user))
        return [doc.get("subscription") for doc in query.stream(timeout=10)]

    def remove(self, subscription: dict) -> None:
        self._devices.document(_device_id(subscription)).delete(timeout=10)


def open_store():
    return FirestoreStore() if os.environ.get("PUSH_STORE") == "firestore" else MemoryStore()
