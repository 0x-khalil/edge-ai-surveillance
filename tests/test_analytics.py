import numpy as np

from edge_surveillance.analytics.events import (
    LineCounter,
    PeopleCounter,
    SceneAnalytics,
    ZoneMonitor,
    segments_intersect,
)


def walk(monitor, xs, y=50.0, track_id=1):
    return [e for f, x in enumerate(xs) for e in monitor.update({track_id: (x, y)}, f)]


def vertical_line(**kwargs):
    # The arrow points down the image, so its right-hand side is the image's left.
    return LineCounter("gate", (100, 0), (100, 100), **kwargs)


def test_segments():
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_intersect((0, 0), (1, 1), (5, 0), (5, 10))


def test_line_directions():
    line = vertical_line()
    assert [e["direction"] for e in walk(line, [150, 120, 80, 50])] == ["in"]
    assert [e["direction"] for e in walk(line, [80, 130], track_id=1)] == ["out"]
    assert (line.count_in, line.count_out) == (1, 1)


def test_jitter_on_line_is_not_counted():
    line = vertical_line(margin=8)
    assert walk(line, [120, 103, 97, 104, 96, 103, 120]) == []


def test_slow_crossing_through_margin_is_counted_once():
    line = vertical_line(margin=8)
    assert len(walk(line, range(120, 80, -1))) == 1


def test_passing_beyond_the_segment_is_not_counted():
    assert walk(vertical_line(), [150, 50], y=140.0) == []


def test_tracks_are_independent():
    line = vertical_line()
    line.update({1: (150, 50), 2: (50, 50)}, 0)
    events = line.update({1: (50, 50), 2: (150, 50)}, 1)
    assert {(e["track_id"], e["direction"]) for e in events} == {(1, "in"), (2, "out")}


def square_zone(**kwargs):
    return ZoneMonitor("vault", [(0, 0), (100, 0), (100, 100), (0, 100)], **kwargs)


def test_zone_alerts_once_after_dwell_and_reports_exit():
    zone = square_zone(dwell_frames=5, grace_frames=2)
    events = walk(zone, [50] * 10 + [200] * 5)
    assert [e["type"] for e in events] == ["zone_intrusion", "zone_exit"]
    assert events[0]["frame"] == 4
    assert events[1]["frames_inside"] == 10
    assert zone.alerts == 1 and not zone.occupants


def test_zone_ignores_short_visit_and_bridges_occlusion():
    zone = square_zone(dwell_frames=5, grace_frames=2)
    assert walk(zone, [50] * 3 + [200] * 5) == []
    zone = square_zone(dwell_frames=5, grace_frames=2)
    events = []
    for frame in (0, 1, 4, 5):  # frames 2 and 3: person not detected
        events += zone.update({1: (50, 50)}, frame)
    assert len(events) == 1


def test_people_counter_ignores_flicker():
    people = PeopleCounter(min_hits=3)
    for ids in ([1, 2], [1], [1, 3], [1]):
        people.update(ids)
    assert (people.current, people.peak, people.unique) == (1, 2, 1)


def test_scene_uses_ground_point():
    scene = {
        "zones": [
            {"name": "z", "polygon": [[0, 90], [100, 90], [100, 110], [0, 110]], "dwell_frames": 1}
        ]
    }
    analytics = SceneAnalytics(scene)
    events = analytics.update(np.array([7]), np.array([[40.0, 0, 60, 100]]), 1)
    assert events[0]["track_id"] == 7
    assert analytics.summary()["zones"] == {"z": {"alerts": 1}}
