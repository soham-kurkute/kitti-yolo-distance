import numpy as np

from kitti_distance.geometry import distance_from_box, ground_point_from_pixel, gt_distance_from_3d_box
from kitti_distance.metrics import iou

K = np.array([[721.5, 0, 609.6], [0, 721.5, 172.9], [0, 0, 1]])


def test_ground_point_roundtrip():
    # a point on the road, 3 m left and 20 m ahead of the camera
    P = np.array([-3.0, 1.65, 20.0])
    u, v, w = K @ P
    est = ground_point_from_pixel(K, u / w, v / w)
    assert np.allclose(est, P, atol=1e-9)


def test_pixel_above_horizon_has_no_distance():
    assert ground_point_from_pixel(K, 600, 100) is None
    assert np.isnan(distance_from_box(K, (500, 50, 700, 120)))


def test_gt_distance_car_straight_ahead():
    # car 10 m ahead, facing along x (ry=0): nearest box point is its side, at z - w/2
    assert np.isclose(gt_distance_from_3d_box(0.0, 10.0, 4.0, 2.0, 0.0), 9.0)


def test_iou():
    assert iou((0, 0, 2, 2), (1, 1, 3, 3)) == 1 / 7
    assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
