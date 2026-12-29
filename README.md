# ShortAssist

**Scroll YouTube Shorts from across the room.**

A webcam-based gesture controller that reads your hand pose with MediaPipe and
fires the keyboard shortcuts.

```
     open palm          two fingers         index up          pinch
    play / pause         prev Short          next Short        mute
```

Built with a webcam, Python, and a Random Forest classifier trained on my own
hand data.

---

## How it works

```
   webcam
        |
        v
   MediaPipe Hand Landmarker  ─> 21 hand landmarks (x, y)
        │
        v
   normalize()  ─>  42-number unit feature vector
        │            (wrist at origin, scaled by hand size)
        v
   Random Forest classifier  ─>  label + confidence
        │            (5 classes: open_palm, two_finger, index_up,
        │             pinch, none)
        v
   smoothing + cooldown  ─>  a stable gesture, once per 1.5 s
        │
        v
   pynput keyboard injection  ─>  press k / up_arrow / down_arrow / m
        │
        v
   YouTube Shorts player (focused browser window)
```

Every frame goes through the same loop; the browser is what makes the keys land
in the right place.

---

## Gesture map

| Gesture            | Held as                                | Sends | Shorts does           |
|--------------------|----------------------------------------|-------|-----------------------|
| `open_palm`        | all five fingers up                    | `k`   | play / pause          |
| `two_finger`       | peace sign (index + middle up)         | `↑`   | previous Short        |
| `index_up`         | only index up                          | `↓`   | next Short            |
| `pinch`            | thumb tip touching index tip           | `m`   | mute / unmute         |

---

## Run the live app

```bash
pip install -r requirement.txt
python predict.py
```

Open YouTube Shorts in your browser, click the video once to give it
keyboard focus, and hold a gesture. Keep the preview window visible but not
focused. it stays above everything else, but keys go to whichever window has
focus.

Close the preview window (X).

---