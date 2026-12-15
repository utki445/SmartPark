"""
Smart Park — Quick Start Script
Sets up database, seeds sample data, and launches the server.
"""

import asyncio
import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from database.db import init_db
from database.seed_owners import seed_from_csv


async def setup():
    print("=" * 50)
    print("  Smart Park - Initial Setup")
    print("=" * 50)

    # 1. Initialize database
    print("\n[1/2] Creating database tables...")
    await init_db()
    print("  [OK] Database initialized")

    # 2. Seed sample owners
    print("\n[2/2] Seeding sample owner data...")
    await seed_from_csv("data/sample_owners.csv")
    print("  [OK] Sample owners loaded")

    print("\n" + "=" * 50)
    print("  Setup complete! Run the server with:")
    print("  python -m uvicorn api.main:app --reload --port 8000")
    print("  Then open http://localhost:8000")
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(setup())
