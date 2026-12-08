# YOLO Parking Monitoring

A parking lot system with YOLO26. It finds cars in a video, checks each parking spot, and counts the free spots in real time.

![alt text](/data/image.png)

> Demo video: open `parking_result.mp4` after you run the predict script (see How to run), or watch the short video in [Releases](../../releases).

## How it works

1. **Source video**: `data/carPark.mp4`. It is 28 seconds long, 1100x720, 24 fps. The camera looks down from the top and does not move.
2. **Cut frames**: `src/extract_frames.py` takes 1 frame every second. We get 28 frames.
3. **Label the frames**: I labeled the 28 frames by hand on Roboflow. There is 1 class, `car`. The data is in YOLO format: train 22, valid 3, test 3 images.
4. **Fine-tune the model**: `src/train_model.py` trains from `yolo26n.pt`, 100 epochs, `imgsz=640`, on a Mac (MPS).
5. **Mark the parking spots**: `src/make_spots.py` opens 1 sample frame. I click in the middle of each spot to save 68 spots to `spots.json`. Each spot is a small square, 45x45 px. This is about 40% of a real parking spot.
6. **Check if a spot is free or not**: `src/predict_parking.py` runs YOLO on each frame of the video. A spot has a car when a car box covers 30% or more of the spot square. A spot with a car is red. A free spot is green. The top left corner shows the free spots, for example `Free: 8/68`.

## Problems I fixed

- **The model saw people and shopping carts as cars.** Their confidence was about 0.34. Real cars were 0.79 to 0.90. So I set `conf=0.5` and removed boxes smaller than 35 px.
- **A free spot turned red because the car in the next spot touched its edge.** Now a car box must cover 30% or more of the spot. A small touch does not count.
- **A spot changed color again and again when YOLO missed a car for a few frames.** For example, a person walked in front of the car. Now a spot is free only when there is no car for 24 frames in a row (1 second).

## Results

I tested `best.pt` on the valid set (3 images, 172 cars, from the same video as the train set):

| Metric | Value |
|---|---|
| Precision | 0.993 |
| Recall | 1.0 |
| mAP50 | 1.0 |
| mAP50-95 | 0.648 |

When I run the model on the full video, the free spots go from 7 to 10 out of 68. This matches the cars that come and go in the video.

Note: the valid set has only 3 images, and they come from the same video as the train set. So these numbers do not show that the model works well on other parking lots or other cameras.

## Project structure

```
├── data/
│   └── carPark.mp4        # source video
├── dataset/               # Roboflow dataset: train / valid / test + data.yaml
├── src/
│   ├── extract_frames.py  # cut 1 frame per second from the video
│   ├── train_model.py     # fine-tune YOLO26
│   ├── make_spots.py      # click to mark parking spots, save spots.json
│   ├── test_one_frame.py  # test the model on 1 frame
│   └── predict_parking.py # run on the video, save parking_result.mp4
├── spots.json             # the 68 parking spots
├── requirements.txt
└── README.md
```

The folders `runs/` and `frames/`, and the file `parking_result.mp4`, are made by the code when it runs. They are in `.gitignore`.

## How to run

You need Python 3.12. Install the libraries with `pip install -r requirements.txt`. Run all commands from the main folder of the project.

```bash
# 1. Cut frames from the video (makes the frames/ folder)
python src/extract_frames.py

# 2. Train the model (makes runs/detect/train/weights/best.pt)
python src/train_model.py

# 3. Mark the parking spots on 1 sample frame (click to add a spot, u = undo, s = save, q = quit)
python src/make_spots.py

# 4. Run on the video, the result is parking_result.mp4
python src/predict_parking.py
```

## Limits

- There is only 1 class, `car`. Parking lots in Vietnam also need a `motorbike` class. The video has no data for this class yet.
- The spots in `spots.json` work only with this camera and this video. If the camera changes, I must mark the spots again.
- I did not test the model on any other parking lot, camera, or video.

## Next steps

- Find a parking video with motorbikes and add the `motorbike` class.
- Test the model on a different parking video to check if it works well in a new place.
- Try a live camera, not only a saved video.

## Sources

- Source video and parking lot idea: [noorkhokhar99/car-parking-finder](https://github.com/noorkhokhar99/car-parking-finder)
- Fine-tune YOLO for parking idea: Labellerr video, [Fine-Tune YOLO for Car Parking Monitoring](https://www.youtube.com/watch?v=CBQ1Qhxyg0o)
- YOLO26 documents: [docs.ultralytics.com/models/yolo26](https://docs.ultralytics.com/models/yolo26)
