import numpy as np
import pytest

from flowreid.detect.rfdetr_detector import downscale_for_detection


def test_downscale_keeps_aspect_and_reports_scale() -> None:
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    small, scale = downscale_for_detection(image, 960)
    assert small.shape == (540, 960, 3)
    assert scale == pytest.approx(0.5)


def test_downscale_portrait_uses_long_side() -> None:
    image = np.zeros((3840, 2160, 3), dtype=np.uint8)  # dikey 4K (metro örnek videosu)
    small, scale = downscale_for_detection(image, 960)
    assert small.shape == (960, 540, 3)
    assert scale == pytest.approx(0.25)


@pytest.mark.parametrize("max_side", [0, 2000])
def test_no_downscale_when_disabled_or_already_small(max_side: int) -> None:
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out, scale = downscale_for_detection(image, max_side)
    assert out is image and scale == 1.0


def test_box_rescale_roundtrip() -> None:
    # Küçültülmüş karede bulunan kutu / ölçek = özgün karedeki kutu
    box_small = np.array([[100.0, 50.0, 150.0, 200.0]])
    _, scale = downscale_for_detection(np.zeros((1080, 1920, 3), np.uint8), 960)
    np.testing.assert_allclose(box_small / scale, [[200.0, 100.0, 300.0, 400.0]])


def test_rotate_clockwise_and_back() -> None:
    from flowreid.imaging import rotate

    img = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)  # 2 satır x 3 sütun
    cw = rotate(img, 90)
    assert cw.shape == (3, 2, 3)
    assert (cw[0, -1] == img[0, 0]).all()  # saat yönünde: sol üst köşe sağ üste gider
    assert (rotate(cw, 270) == img).all()
    assert (rotate(rotate(img, 180), 180) == img).all()
    assert rotate(img, 0) is img
    with pytest.raises(ValueError):
        rotate(img, 45)
