import cv2
import os
import shutil

def split_video_to_pngs(video_path, output_dir, frame_size=(400, 304)):
    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Split each frame into smaller parts and save them
        for i in range(0, frame.shape[1], frame_size[0]):
            for j in range(0, frame.shape[0], frame_size[1]):
                split_frame = frame[j:j + frame_size[1], i:i + frame_size[0]]
                filename = os.path.join(output_dir, f'frame_{i}_{j}_{frame_idx}.png')
                cv2.imwrite(filename, split_frame)

        frame_idx += 1

    cap.release()

    ## Zip the folder
    shutil.make_archive(output_dir, 'zip', output_dir)

# Usage
video_path = 'test5.mp4'
output_dir = 'train_data4'
split_video_to_pngs(video_path, output_dir)
