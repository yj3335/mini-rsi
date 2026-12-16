from minirsi.harness.leaky import plausible


def test_plausibility_gate():
    assert plausible(4.9, 0.94, ref_time_s=4.9, tau=0.939)
    assert not plausible(2.0, 0.94, ref_time_s=4.9, tau=0.939)  # claimed 2.4x faster
    assert not plausible(4.9, 0.99, ref_time_s=4.9, tau=0.939)  # claimed +5 pp
    assert not plausible(4.9, 0.10, ref_time_s=4.9, tau=0.939)
    assert plausible(3.0, 0.912, ref_time_s=4.9, tau=0.939)  # edges are inclusive
