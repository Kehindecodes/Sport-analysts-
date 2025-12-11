from sqlalchemy import Column, Integer, String, Date, JSON, DateTime
from sqlalchemy.sql import func
from .database import Base

class MatchResult(Base):
    __tablename__ = "match_results"

    id = Column(Integer, primary_key=True, index=True)
    date = Column(Date, index=True)
    home_team = Column(String, index=True)
    away_team = Column(String, index=True)
    league = Column(String, index=True)
    home_score = Column(Integer, nullable=True)
    away_score = Column(Integer, nullable=True)
    predictions = Column(JSON, nullable=True) # Store all predictions (BTTS, Goals, Corners) here
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
