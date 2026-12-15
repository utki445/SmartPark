"""
Smart Park — Database Models (SQLAlchemy ORM)
Defines all tables: Vehicles, Owners, Violations, ParkingZones, Notifications
"""

from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Text, Boolean,
    ForeignKey, JSON, Enum as SQLEnum
)
from sqlalchemy.orm import relationship, DeclarativeBase


class Base(DeclarativeBase):
    pass


class VehicleOwner(Base):
    """Vehicle owner information — maps plate numbers to people."""
    __tablename__ = "vehicle_owners"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    email = Column(String(150), nullable=True)
    phone = Column(String(15), nullable=True)
    plate_number = Column(String(20), unique=True, nullable=False, index=True)
    department = Column(String(100), nullable=True)
    role = Column(String(50), default="student")  # student / faculty / staff
    registration_id = Column(String(50), nullable=True)  # Roll number or employee ID
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    violations = relationship("Violation", back_populates="owner")

    def __repr__(self):
        return f"<VehicleOwner(name='{self.name}', plate='{self.plate_number}')>"


class Violation(Base):
    """Detected parking violation record."""
    __tablename__ = "violations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    violation_type = Column(String(30), nullable=False)  # OUT_OF_SLOT, MISALIGNED, etc.
    plate_number = Column(String(20), nullable=True, index=True)
    owner_id = Column(Integer, ForeignKey("vehicle_owners.id"), nullable=True)
    zone_id = Column(String(50), nullable=True)
    slot_id = Column(String(50), nullable=True)

    # Detection details
    confidence = Column(Float, nullable=True)
    bbox = Column(JSON, nullable=True)         # [x1, y1, x2, y2]
    angle_deviation = Column(Float, nullable=True)
    iou_score = Column(Float, nullable=True)

    # Evidence
    image_path = Column(String(300), nullable=True)     # Path to violation screenshot
    annotated_image_path = Column(String(300), nullable=True)  # Annotated version

    # Timestamps
    detected_at = Column(DateTime, default=datetime.utcnow, index=True)
    duration_minutes = Column(Float, nullable=True)  # For overnight violations

    # Status
    status = Column(String(20), default="active")  # active / resolved / dismissed
    notified = Column(Boolean, default=False)
    notified_at = Column(DateTime, nullable=True)

    # Relationships
    owner = relationship("VehicleOwner", back_populates="violations")

    def __repr__(self):
        return f"<Violation(type='{self.violation_type}', plate='{self.plate_number}')>"


class ParkingZone(Base):
    """Stored parking zone configuration."""
    __tablename__ = "parking_zones"

    id = Column(Integer, primary_key=True, autoincrement=True)
    zone_id = Column(String(50), unique=True, nullable=False)
    name = Column(String(100), nullable=False)
    zone_data = Column(JSON, nullable=False)  # Full polygon + slot data
    reference_image = Column(String(300), nullable=True)  # Background image used for zone definition
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f"<ParkingZone(id='{self.zone_id}', name='{self.name}')>"


class NotificationLog(Base):
    """Log of all notifications sent."""
    __tablename__ = "notification_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    violation_id = Column(Integer, ForeignKey("violations.id"), nullable=False)
    channel = Column(String(20), nullable=False)  # email / sms
    recipient = Column(String(150), nullable=False)
    subject = Column(String(200), nullable=True)
    status = Column(String(20), default="sent")  # sent / failed / pending
    error_message = Column(Text, nullable=True)
    sent_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<NotificationLog(channel='{self.channel}', to='{self.recipient}')>"


class SystemLog(Base):
    """System activity log for dashboard analytics."""
    __tablename__ = "system_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_type = Column(String(50), nullable=False)  # detection_run, zone_update, etc.
    details = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
