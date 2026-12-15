"""
Smart Park — Seed Owner Database from CSV
Import vehicle owner data from a CSV file into the database.
"""

import csv
import asyncio
from pathlib import Path
from sqlalchemy import select

from database.db import async_session, init_db
from database.models import VehicleOwner


async def seed_from_csv(csv_path: str):
    """Import owners from CSV. Skips duplicates based on plate_number."""
    await init_db()

    csv_file = Path(csv_path)
    if not csv_file.exists():
        print(f"CSV file not found: {csv_path}")
        return

    async with async_session() as session:
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            added = 0
            skipped = 0

            for row in reader:
                plate = row.get("plate_number", "").strip().upper()
                if not plate:
                    continue

                # Check if already exists
                existing = await session.execute(
                    select(VehicleOwner).where(VehicleOwner.plate_number == plate)
                )
                if existing.scalar_one_or_none():
                    skipped += 1
                    continue

                owner = VehicleOwner(
                    name=row.get("name", "Unknown").strip(),
                    email=row.get("email", "").strip() or None,
                    phone=row.get("phone", "").strip() or None,
                    plate_number=plate,
                    department=row.get("department", "").strip() or None,
                    role=row.get("role", "student").strip(),
                    registration_id=row.get("registration_id", "").strip() or None,
                )
                session.add(owner)
                added += 1

            await session.commit()

    print(f"Seed complete: {added} added, {skipped} skipped (duplicate plates)")


if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_owners.csv"
    asyncio.run(seed_from_csv(csv_path))
