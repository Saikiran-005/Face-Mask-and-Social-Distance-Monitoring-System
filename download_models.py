"""Download OpenCV's pretrained SSD face detector (res10, ~10 MB). Run once."""
import urllib.request

from config import DNN_PROTO, DNN_WEIGHTS, MODELS_DIR

FILES = {
    DNN_PROTO: "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt",
    DNN_WEIGHTS: "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
                 "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
}
MODELS_DIR.mkdir(exist_ok=True)
for path, url in FILES.items():
    if path.exists():
        print("already have", path.name)
        continue
    print("downloading", path.name, "...")
    urllib.request.urlretrieve(url, path)
print("done")
