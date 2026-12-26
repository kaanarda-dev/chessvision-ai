"""One OpenCV event loop for the annotation editor and the inspector."""

import cv2


def loop(title: str, viewer, *, lower=True) -> None:
    """viewer offers draw, key and click. Nothing here reads the desktop."""
    changed = [True]

    def mouse(event, x, y, _flags, _data):
        if event == cv2.EVENT_LBUTTONDOWN and viewer.click(x, y):
            changed[0] = True

    try:
        cv2.namedWindow(title)
        cv2.setMouseCallback(title, mouse)
        while True:
            if changed[0]:
                cv2.imshow(title, viewer.draw())
                changed[0] = False
            code = cv2.waitKey(30)
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if code != -1:
                changed[0] = True
                key = chr(code & 255)
                if not viewer.key(key.lower() if lower else key):
                    break
    finally:
        cv2.destroyAllWindows()
