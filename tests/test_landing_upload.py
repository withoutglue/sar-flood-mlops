"""Which local Scenes to upload to `landing/`: rerunnable, never overwriting a different file."""

from sarflood.ingest.landing_upload import plan_uploads


def test_new_scenes_are_uploaded():
    plan = plan_uploads(local={"a.tif": 10, "b.tif": 20}, remote={})
    assert plan.upload == ["a.tif", "b.tif"] and plan.skip == [] and plan.conflicts == []


def test_a_scene_already_there_with_the_same_size_is_skipped():
    plan = plan_uploads(local={"a.tif": 10, "b.tif": 20}, remote={"a.tif": 10})
    assert plan.upload == ["b.tif"] and plan.skip == ["a.tif"]


def test_a_scene_there_with_another_size_is_a_conflict_not_an_overwrite():
    plan = plan_uploads(local={"a.tif": 10}, remote={"a.tif": 7})
    assert plan.upload == [] and plan.conflicts == ["a.tif"]


def test_remote_files_without_a_local_scene_are_left_alone():
    plan = plan_uploads(local={"a.tif": 10}, remote={"Bolivia_103757_S1Hand.tif": 5})
    assert plan.upload == ["a.tif"] and plan.skip == [] and plan.conflicts == []
