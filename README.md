<div align="center">

# RehabCoach AI

**An exercise coach in any camera.** It recognises the exercise, counts your reps and checks your form, with no wearables.

<img src="assets/demo.gif" width="380" alt="RehabCoach AI spotting a bad squat, counting squats, push-ups and lateral raises">

[Watch the full video](https://github.com/shafaymirza/RehabCoachAI/releases/download/v1.0/RehabCoachAI_demo.mp4)

</div>

## Try it

```bash
git clone https://github.com/shafaymirza/RehabCoachAI
cd RehabCoachAI
pip install -e .

rehabcoach webcam                          # live coaching, press q to stop
rehabcoach workout.mp4 --out runs/day1     # annotated video + reps.csv + summary.json
rehabcoach workout.mp4 --exercise squats   # skip automatic recognition
```

The models download on first run. Python 3.10 or newer, no GPU needed.

## How it works

| Step | What happens |
|---|---|
| 1. Pose | YOLO11-pose finds 17 body joints in every frame |
| 2. Recognise | A small temporal convolution network (255k parameters) reads 3 seconds of motion and names the exercise |
| 3. Count | The main joint angle has to swing far enough and come back. That is one rep |
| 4. Check form | Every rule is a joint angle with a threshold, so the coach can always say why. Squats also use a model trained on labelled photos |

**Ten exercises:** squats, lunges, push-ups, sit-ups, bicep curls, tricep extensions, dumbbell rows, shoulder presses, lateral raises, jumping jacks.

## Results

All scores are on data the models never trained on. The first two rows run the whole pipeline on real video: YOLO11m-pose finds the skeletons, then the coach does the rest.

| Test | Result |
|---|---|
| Exercise recognition, new people (5 MM-Fit sessions) | **95.5%** of exercise windows, macro F1 0.965 with rest included |
| Rep counting, new people (139 sets) | **1,332** counted of **1,399** performed |
| | 77.7% of sets exactly right, 87.8% within one rep |
| Rep counting, new sets from people in the training data (90 sets) | 97.8% of sets exactly right |
| Squat form, unseen scenes (969 photos) | **97.5%** correct, macro F1 0.975 |

### One camera angle was not enough

MM-Fit was filmed by one fixed camera. My first model scored over 99% on the validation sessions, then labelled curls and squats as "rest" in outside videos. The fix was to train on MM-Fit's 3D poses as well, seen by a virtual camera at a random angle. After that it recognised push-ups, curls, lunges, lateral raises and jumping jacks in stock footage it had never seen.

## Known limits

- Squats and sit-ups are undercounted when the movement is shallow or the first or last rep is cut short.
- Tricep extensions are the hardest to count. The arm is often hidden behind the head.
- Only squat form has been scored against labelled data. The other form rules are sensible joint angle limits, not a validated assessment.
- The squat model can also spot raised heels in photos, but that cue is switched off because it fired wrongly on moving video.
- This is an exercise demo. It is not a medical device and does not give medical advice.

## Train it yourself

```bash
pip install -e .[dev] requests
python tools/download_mmfit.py     # labels and poses only
python tools/convert_mmfit.py
python tools/train_exercise.py 14  # about 10 minutes on a laptop CPU
python tools/eval_reps.py
pytest
```

For the squat model, put the Squat Dataset zip at `data/raw/squat/d.zip`, then run `tools/squat_kpts.py` and `tools/train_squat.py`. The full video test uses the skeletons from `kaggle/extract`, followed by `tools/eval_yolo.py`.

## Credits

- **MM-Fit** by Strömbäck, Huang and Radu, *MM-Fit: Multimodal Deep Learning for Automatic Exercise Logging across Sensing Devices*, IMWUT 2020. [Zenodo](https://zenodo.org/records/7672767), CC BY 4.0
- **Squat Dataset**, [Zenodo](https://zenodo.org/records/17558630), CC BY 4.0. Two photos appear in the demo with faces blurred and skeletons drawn on top
- **YOLO11-pose** by [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0
- Demo clips from [Pexels](https://www.pexels.com)

## License

AGPL-3.0. Built by [Shafay Mirza](https://github.com/shafaymirza).
