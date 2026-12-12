# YOLO26 Parking Monitoring

Parking occupancy monitoring from a fixed top-down camera. A fine-tuned YOLO26n model detects cars, and occupancy logic decides whether each of the 68 defined spots is free or occupied.

![Demo on the training video](data/demo.png)

Green spots are free, red spots are occupied. The counter in the corner shows free spots out of 68.

## How it works

1. **Detection.** YOLO26n fine-tuned from COCO weights on 28 self-labeled frames from one top-down parking video (Roboflow, class `car`, split 22 train / 3 valid / 3 test, 100 epochs on Mac MPS).
2. **Spot definition.** 68 spots defined once on a sample frame and stored in `spots.json`. Each spot is a small square at the center of the bay.
3. **Occupancy rule.** A spot counts as occupied when a detected car box overlaps at least 30% of the spot square. Detections use confidence 0.5 and boxes smaller than 35px are filtered out.
4. **Anti-flicker.** A spot flips to occupied immediately on detection, but flips back to free only after 24 consecutive empty frames, so brief detection dropouts do not make the counter blink.

## Results

### Same video (validation)

Validated on 3 held-out frames from the same video, 172 car instances:

| Metric | Value |
|---|---|
| Precision | 0.993 |
| Recall | 1.0 |
| mAP50 | 1.0 |
| mAP50-95 | 0.648 |

This only shows the model learned this scene. It does not prove generalization, so the model was also tested on an external dataset.

### Different lot, oblique view (cross-lot test)

Tested on 27 images from a different parking dataset with an oblique camera angle, 1,490 labeled spots, using the same occupancy rule:

| Metric | Value |
|---|---|
| Occupancy accuracy | 65.84% |
| False positives | 63 |
| False negatives | 446 |

Misses dominate. The model was trained on top-down views with uniform car sizes, so it struggles with oblique angles, perspective scale changes, and cars that get split into partial boxes near the camera.

![Cross-lot sample 1](data/cross_lot_1.png)

![Cross-lot sample 2](data/cross_lot_2.png)

In the cross-lot samples, blue boxes are detected cars. Red spots are predicted occupied, green predicted free, and yellow spots are wrong predictions against the dataset labels.

## Limitations and next steps

- Training data is one video, one angle, one car size range. More lots and angles are the first improvement.
- Spot polygons in other datasets are rotated; the current rule uses axis-aligned rectangles, which overestimates spot area and causes chained errors. Polygon overlap would fix this.
- Lower confidence threshold and larger inference size should recover some missed distant cars, at the cost of more false positives.
- A `motorbike` class is planned for Vietnamese parking lots.

## Run

```bash
pip install ultralytics opencv-python
python predict_parking.py
```

Input video path, model weights, and thresholds are set at the top of `predict_parking.py`. Output is `parking_result.mp4` with spots, car boxes, and the free-spot counter drawn on each frame.
