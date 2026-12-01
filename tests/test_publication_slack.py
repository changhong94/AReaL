from areal.trainer.publication_slack import PublicationSlack


def test_learns_only_real_prior_exposure():
    p = PublicationSlack()
    for version in range(1, 5):
        t = version * 10.0
        assert p.begin(version, 4, t) == 0
        p.published(version, t + 1)
        p.ready(version + 1, t + 5)
    assert p.begin(5, 8, 50) == 1
    p.last["hold"] = 0.8
    p.published(5, 52)
    p.ready(6, 53)
    assert len(p.samples) == 4
    assert p.begin(6, 0, 60) == 0
    p.published(6, 61)
    p.ready(7, 61)
    assert len(p.samples) == 4


def test_no_free_gap_when_samples_matured_during_transfer():
    p = PublicationSlack()
    for version in range(1, 15):
        assert p.begin(version, 6, version * 5.0) == 0
        p.published(version, version * 5.0 + 1)
        p.ready(version + 1, version * 5.0 + 1.01)
    assert len(p.samples) == 12
    assert p.begin(15, 8, 75.0) == 0


def test_missing_or_out_of_order_publication_does_not_seed_forecast():
    p = PublicationSlack()
    assert p.begin(1, 4, 11.0) == 0
    p.published(3, 12.0)
    p.ready(2, 16.0)
    assert not p.samples
    p.begin(2, 4, 17.0)
    p.published(2, 16.0)
    p.ready(3, 19.0)
    assert not p.samples
