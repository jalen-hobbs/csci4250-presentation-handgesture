
import cv2
import mediapipe as mp
import pyautogui
import time
import math

CAMERA_INDEX = 0
MODEL_PATH = "hand_landmarker.task"

# Video resolution
VIDEO_X = 960
VIDEO_Y = 540

# Timing settings
COOLDOWN = 5.0
HOLD_SECONDS = 2.0
FIST_HOLD = 2.0

# Hand position zones
LEFT_ZONE = 0.30
RIGHT_ZONE = 0.70

pyautogui.FAILSAFE = True

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_up(hand, tip, joint):
    return hand[tip].y < hand[joint].y


def recognize_gesture(hand):

    index = finger_up(hand, 8, 6)
    middle = finger_up(hand, 12, 10)
    ring = finger_up(hand, 16, 14)
    pinky = finger_up(hand, 20, 18)

    thumb = distance(hand[4], hand[5]) > distance(hand[3], hand[5])

    # Point gesture
    if index and not middle and not ring and not pinky:
        return "point"

    # Open hand: all five fingers extended
    if index and middle and ring and pinky and thumb:
        return "open"

    # Fist: fingers down
    if not index and not middle and not ring and not pinky:
        return "fist"

    return "other"


def main():

    camera = cv2.VideoCapture(CAMERA_INDEX)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_X)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_Y)

    if not camera.isOpened():
        print("Cannot open webcam.")
        return

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )

    # --------------------------------
    # ACTION VARIABLES
    # --------------------------------

    last_action = time.monotonic() - COOLDOWN

    # Pointer tracking
    pointing = False

    # Slide tracking
    zone_start = None
    active_zone = None
    slide_armed = True

    # Fist tracking
    fist_start = None
    fist_done = False

    start_time = time.monotonic()

    try:

        with HandLandmarker.create_from_options(options) as detector:

            while True:

                success, frame = camera.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int(
                    (time.monotonic() - start_time) * 1000
                )

                result = detector.detect_for_video(image, timestamp)

                now = time.monotonic()

                status = "Show your hand"
                gesture = "none"

                # Check cooldown
                action_ready = (
                    now - last_action >= COOLDOWN
                )

                if result.hand_landmarks:

                    hand = result.hand_landmarks[0]

                    gesture = recognize_gesture(hand)

                    # Hand position
                    x = hand[0].x
                    y = hand[0].y

                    h, w = frame.shape[:2]

                    # Draw landmarks
                    for landmark in hand:

                        px = int(landmark.x * w)
                        py = int(landmark.y * h)

                        cv2.circle(
                            frame,
                            (px, py),
                            4,
                            (0, 255, 0),
                            -1
                        )

                    # --------------------------------
                    # POINT GESTURE: VIDEO CLICK
                    # --------------------------------

                    if gesture == "point":

                        if not pointing:

                            if action_ready:

                                pyautogui.click(
                                    VIDEO_X,
                                    VIDEO_Y
                                )

                                last_action = time.monotonic()

                                status = "VIDEO CLICK"

                            else:

                                status = "Pointer: cooldown"

                        pointing = True

                    else:

                        pointing = False

                    # --------------------------------
                    # OPEN HAND: SLIDE CONTROLS
                    # --------------------------------

                    if gesture == "open":

                        # Determine hand zone
                        if x >= RIGHT_ZONE:

                            current_zone = "right"

                        elif x <= LEFT_ZONE:

                            current_zone = "left"

                        else:

                            current_zone = None

                        # Leaving a side zone rearms slide control
                        if current_zone is None:

                            slide_armed = True
                            zone_start = None
                            active_zone = None

                            status = "Open hand: move to side"

                        elif slide_armed:

                            # Start timer when entering a zone
                            if current_zone != active_zone:

                                active_zone = current_zone
                                zone_start = now

                            if zone_start is not None:

                                elapsed = now - zone_start

                                remaining = HOLD_SECONDS - elapsed

                                if remaining > 0:

                                    status = (
                                        f"Hold {active_zone}: "
                                        f"{remaining:.1f}s"
                                    )

                                elif not action_ready:

                                    cooldown_left = (
                                        COOLDOWN -
                                        (now - last_action)
                                    )

                                    status = (
                                        f"Cooldown: "
                                        f"{max(0, cooldown_left):.1f}s"
                                    )

                                else:

                                    # Execute exactly one slide action
                                    if active_zone == "right":

                                        pyautogui.press("right")

                                        status = "NEXT SLIDE"

                                    elif active_zone == "left":

                                        pyautogui.press("left")

                                        status = "PREVIOUS SLIDE"

                                    # Start cooldown
                                    last_action = time.monotonic()

                                    # Disarm until hand leaves side zone
                                    slide_armed = False

                                    zone_start = None
                                    active_zone = None

                        else:

                            status = "Move hand to center to reset"

                    else:

                        # Rearm when open-hand gesture is released
                        slide_armed = True
                        zone_start = None
                        active_zone = None

                    # --------------------------------
                    # FIST: CLOSE POWERPOINT
                    # --------------------------------

                    in_center = (
                        0.35 <= x <= 0.65
                        and 0.25 <= y <= 0.75
                    )

                    if gesture == "fist" and in_center:

                        if fist_start is None:

                            fist_start = now

                        elapsed = now - fist_start

                        remaining = FIST_HOLD - elapsed

                        status = (
                            f"Hold fist: {max(0, remaining):.1f}s"
                        )

                        if remaining <= 0 and not fist_done:

                            pyautogui.hotkey("alt", "f4")

                            status = "CLOSE POWERPOINT"

                            fist_done = True

                    else:

                        fist_start = None
                        fist_done = False

                    # --------------------------------
                    # DISPLAY COOLDOWN
                    # --------------------------------

                    now = time.monotonic()

                    if (
                        now - last_action < COOLDOWN
                        and gesture in ("point", "open")
                    ):

                        cooldown_left = (
                            COOLDOWN - (now - last_action)
                        )

                        if gesture == "point":
                            status = (
                                f"Pointer cooldown: "
                                f"{cooldown_left:.1f}s"
                            )

                        elif not slide_armed:
                            status = "Move hand to center to reset"

                        elif active_zone is not None:
                            status = (
                                f"Cooldown: "
                                f"{cooldown_left:.1f}s"
                            )

                else:

                    # Reset when hand disappears
                    pointing = False

                    zone_start = None
                    active_zone = None
                    slide_armed = True

                    fist_start = None
                    fist_done = False

                # --------------------------------
                # DISPLAY INFORMATION
                # --------------------------------

                cv2.putText(
                    frame,
                    "Gesture: " + gesture,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    status,
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "Press q to quit",
                    (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                cv2.imshow(
                    "Slide Gesture Controls",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()



