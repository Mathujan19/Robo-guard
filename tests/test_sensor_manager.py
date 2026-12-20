"""Unit tests for robotics/sensor_manager.py and the limits and sample shapes.
 
They need no webcam, no model and no hardware. The time is passed in as a number.
"""
 
import math
 
import pytest
from pydantic import ValidationError
 
from models.safety import SafetyLimits, SensorSample, SensorStatus
from robotics.sensor_manager import SensorManager
 
NOW = 100.0
 
 
def read(value, timestamp=NOW, now=NOW):
    sensors = SensorManager()
    sensors.update("front", value, timestamp)
    return sensors.read("front", now)
 
 
# ---------------------------------------------------------------- missing
def test_a_sensor_that_never_reported_is_missing():
    assert SensorManager().read("front", NOW).status == SensorStatus.MISSING
 
 
def test_a_none_value_is_missing():
    assert read(None).status == SensorStatus.MISSING
 
 
# ---------------------------------------------------------------- valid
def test_a_fresh_sensible_number_is_valid():
    sample = read(120.5)
    assert sample.status == SensorStatus.VALID
    assert sample.distance_cm == 120.5
 
 
def test_an_integer_is_accepted():
    assert read(80).distance_cm == 80.0
 
 
def test_the_range_limits_themselves_are_valid():
    assert read(2.0).status == SensorStatus.VALID
    assert read(400.0).status == SensorStatus.VALID
 
 
def test_a_reading_exactly_at_the_age_limit_is_still_valid():
    assert read(100.0, timestamp=NOW - 0.5).status == SensorStatus.VALID
 
 
def test_a_tiny_clock_difference_into_the_future_is_tolerated():
    assert read(100.0, timestamp=NOW + 0.01).status == SensorStatus.VALID
 
 
# ---------------------------------------------------------------- invalid values
@pytest.mark.parametrize(
    "value",
    ["120", "far", True, False, [1, 2], {"cm": 5}, float("nan"), math.inf, -math.inf, 1.9, 400.1, -5.0, 0.0],
    ids=["numeric string", "text", "True", "False", "list", "dict", "nan", "inf", "-inf", "below min", "above max", "negative", "zero"],
)
def test_nonsense_values_are_invalid(value):
    sample = read(value)
    assert sample.status == SensorStatus.INVALID
    assert sample.distance_cm is None
 
 
# ---------------------------------------------------------------- stale and time problems
def test_an_old_reading_is_stale():
    assert read(100.0, timestamp=NOW - 0.51).status == SensorStatus.STALE
 
 
def test_a_timestamp_in_the_future_is_invalid():
    assert read(100.0, timestamp=NOW + 5.0).status == SensorStatus.INVALID
 
 
@pytest.mark.parametrize("timestamp", [None, "now", float("nan"), math.inf, True])
def test_an_unusable_timestamp_is_invalid(timestamp):
    assert read(100.0, timestamp=timestamp).status == SensorStatus.INVALID
 
 
@pytest.mark.parametrize("now", [None, "now", float("nan"), math.inf])
def test_an_unusable_current_time_is_invalid(now):
    assert read(100.0, now=now).status == SensorStatus.INVALID
 
 
# ---------------------------------------------------------------- bookkeeping
def test_the_newest_update_replaces_the_old_one():
    sensors = SensorManager()
    sensors.update("front", 50.0, NOW)
    sensors.update("front", 90.0, NOW)
    assert sensors.read("front", NOW).distance_cm == 90.0
 
 
def test_sensors_are_kept_apart_by_name():
    sensors = SensorManager()
    sensors.update("front", 50.0, NOW)
    assert sensors.read("rear", NOW).status == SensorStatus.MISSING
 
 
def test_custom_limits_are_used():
    sensors = SensorManager(SafetyLimits(max_age_s=5.0))
    sensors.update("front", 100.0, NOW - 3.0)
    assert sensors.read("front", NOW).status == SensorStatus.VALID
 
 
# ---------------------------------------------------------------- shapes
def test_limits_must_be_in_order():
    with pytest.raises(ValidationError):
        SafetyLimits(min_turn_cm=50.0, min_forward_cm=40.0)
 
 
def test_limits_must_be_positive():
    with pytest.raises(ValidationError):
        SafetyLimits(max_age_s=0)
 
 
def test_a_valid_sample_needs_a_distance():
    with pytest.raises(ValidationError):
        SensorSample(status=SensorStatus.VALID)
 
 
def test_only_a_valid_sample_may_carry_a_distance():
    with pytest.raises(ValidationError):
        SensorSample(status=SensorStatus.STALE, distance_cm=50.0)