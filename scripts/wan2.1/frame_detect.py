import cv2

video_path = "/gemini/platform/public/aigc/jialun/caoxiao/dataset/score_6/input_video/0.mp4"
cap = cv2.VideoCapture(video_path)

frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

cap.release()

print("Total frames:", frame_count)
print("FPS:", fps)