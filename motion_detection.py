import cv2 as cv
import numpy as np


def camshift(image, templates, window_locations, iterations, tolerance, is_two_d_hist):
    new_window_locations = []

    for i, window in enumerate(window_locations):
        x, y, w, h = window
        iteration = 0

        while iteration < iterations:

            region_of_interest = image[y:y + h, x:x + w]

            region_of_interest_hsv = cv.cvtColor(region_of_interest,
                                               cv.COLOR_BGR2HSV)  # HSV
            back_projection = calculate_back_projection(region_of_interest_hsv, templates[i],
                                                                is_two_d_hist)

            weights = kernel(back_projection, w)

            if np.sum(weights) == 0:
                break

            weighted_x = int(np.sum(weights * np.arange(x, x + w)) / np.sum(weights))
            weighted_y = int(np.sum(weights * np.arange(y, y + h)) / np.sum(weights))

            new_x = weighted_x - w // 2
            new_y = weighted_y - h // 2

            if np.allclose((new_x, new_y), (x, y), atol=tolerance):
                break

            x, y = new_x, new_y

            iteration += 1

        new_window_locations.append((x, y, int(w), int(h)))

    return new_window_locations


def calculate_back_projection(image, histogram, is_two_d_hist):
    if is_two_d_hist == False:
        hue = image[:, :, 0]  # Hue channel

        back_projection = np.zeros_like(hue, dtype=np.float32)

        for i in range(hue.shape[0]):
            for j in range(hue.shape[1]):
                back_projection[i, j] = histogram[hue[i, j]]

    else:
        hue = image[:, :, 0]
        sat = image[:, :, 1]

        back_projection = np.zeros_like(hue, dtype=np.float32)

        for i in range(hue.shape[0]):
            for j in range(hue.shape[1]):
                back_projection[i, j] = histogram[hue[i, j], sat[i, j]]

    return back_projection


def kernel(distances, window_size):
    return (1 / (window_size * np.sqrt(2 * np.pi))) * np.exp(-0.5 * np.power((distances / window_size), 2))


def detect_motion(cap, num_objects=1):
    success, frame1 = cap.read()
    success, frame2 = cap.read()

    windows = []

    while cap.isOpened():
        frame_difference = cv.absdiff(frame1, frame2)

        grayscale_difference = cv.cvtColor(frame_difference, cv.COLOR_BGR2GRAY)
        _, threshold = cv.threshold(grayscale_difference, 10, 255, cv.THRESH_BINARY)

        contours, _ = cv.findContours(threshold, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            if len(windows) >= num_objects:
                break

            if cv.contourArea(contour) > 1000:
                x, y, w, h = cv.boundingRect(contour)
                center_x = x + w // 2
                center_y = y + h // 2

                windows.append((center_x, center_y, 75, 75))

        frame1 = frame2
        success, frame2 = cap.read()

        if not success:
            break

        if len(windows) >= num_objects:
            break

    return windows


def calculate_features(window_locations, first_frame, is_two_d_hist):
    templates = []
    for window in window_locations:
        x, y, w, h = window
        window_image = first_frame[y:y + h, x:x + w]

        window_hsv = cv.cvtColor(window_image, cv.COLOR_BGR2HSV)

        histogram = calculate_histogram(window_hsv, is_two_d_hist)
        templates.append(histogram)

    return templates


def calculate_histogram(window_hsv, is_two_d_hist, num_bins=180):

    if is_two_d_hist == False:
        histogram = np.zeros(
            shape=(num_bins))

        hue = window_hsv[:, :, 0]  # Hue channel

        for i in range(hue.shape[0]):
            for j in range(hue.shape[1]):
                histogram[hue[i, j]] += 1

    else:
        histogram = np.zeros((num_bins, num_bins))

        hue = window_hsv[:, :, 0]
        sat = window_hsv[:, :, 1]

        for i in range(hue.shape[0]):
            for j in range(hue.shape[1]):
                histogram[hue[i, j], sat[i, j]] += 1

    return histogram


if __name__ == "__main__":
    detection_mode = "automatic"
    is_two_d_hist = False
    cap = cv.VideoCapture('video_location/video.mp4')

    if not cap.isOpened():
        print("Error: Video does not exist or could not be loaded successfully.")
        exit(1)

    iterations = 10
    tolerance = 1

    window_locations = list()

    if detection_mode == "manual":
        window_locations.append((170, 140, 30, 30))
        window_locations.append((350, 220, 150, 150))
    else:
        window_locations = detect_motion(cap, num_objects=2)
        print(window_locations)

    success, first_frame = cap.read()
    templates = calculate_features(window_locations, first_frame, is_two_d_hist)

    while True:
        success, frame = cap.read()
        if not success:
            break

        new_window_locations = camshift(frame, templates, window_locations, iterations, tolerance, is_two_d_hist)
        window_locations = new_window_locations

        for window in new_window_locations:
            x, y, w, h = window

            cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv.imshow('Result', frame)
        if cv.waitKey(30) & 0xFF == ord('q'):
            break