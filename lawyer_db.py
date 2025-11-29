# lawyer_db.py
from sqlalchemy import create_engine, Column, Integer, String, Float, MetaData, Table, select
from typing import Optional

DB_URL = "sqlite:///lawyers.db"
engine = create_engine(DB_URL, echo=False)
meta = MetaData()

lawyers = Table(
    "lawyers",
    meta,
    Column("id", Integer, primary_key=True),
    Column("name", String, nullable=False),
    Column("city", String, nullable=False),
    Column("expertise", String, nullable=False),
    Column("rating", Float, nullable=False),
)

def init_db():
    meta.create_all(engine)


def add_lawyer(name: str, city: str, expertise: str, rating: float):
    with engine.begin() as conn:
        conn.execute(
            lawyers.insert().values(
                name=name,
                city=city,
                expertise=expertise,
                rating=rating
            )
        )


def search_lawyers(
    city: Optional[str] = None,
    expertise: Optional[str] = None,
    min_rating: float = 0.0
):
    with engine.connect() as conn:
        query = select(lawyers)

        if city:
            query = query.where(lawyers.c.city.ilike(f"%{city}%"))

        if expertise:
            query = query.where(lawyers.c.expertise.ilike(f"%{expertise}%"))

        if min_rating > 0:
            query = query.where(lawyers.c.rating >= min_rating)

        rows = conn.execute(query).fetchall()

        return [dict(r) for r in rows]
