# 📡 TelecomSight-5G

### *Once upon a time, a tall tower stood in the rain and wind, and nobody noticed it was getting hurt...*

---

## 🎬 The Story

Cell towers are everywhere. They give us our phone calls, our internet, our Netflix. But they stand outside 24/7 — in storms, in heat, in freezing cold — and slowly, quietly, they start to break down.

A bolt loosens. Rust creeps in. A tiny crack appears.

By the time a human climber notices, it's already expensive to fix.

**TelecomSight-5G sends a drone to check on the tower — like a doctor's checkup, but from the sky.**

The drone flies a slow circle around the tower, scanning every inch with its camera. The AI looks at each image and says: *"This bolt is loose. This panel has corrosion. This cable looks fine."*

No human has to climb. No damage goes unnoticed.

---

## 🧩 How It Works (The Simple Version)

```
🛸 Drone flies a 360° orbit around the tower
        ↓
📷 Camera captures every surface (RGB + Infrared)
        ↓
🔍 AI scans for corrosion, cracks, and loose parts
        ↓
🗺️ Each tower zone gets a status: ✅ OK or ⚠️ Issue
        ↓
📋 You get a full inspection report
```

Five steps. Fly → Capture → Detect → Map → Report.

---

## 🚀 Try It Yourself

**Step 1:** Install the ingredients
```bash
pip install -r requirements.txt
```

**Step 2:** Feed it a tower inspection video
```bash
python main.py --source tower_footage.mp4 --show-zones --show-hud --export-report
```

**Step 3:** Watch the drone doctor at work 🩺

---

## 🎨 What You'll See

- 🟡 **Yellow boxes** → Corrosion (rust, paint peeling)
- 🔴 **Red boxes** → Structural cracks (needs attention!)
- 🩷 **Pink boxes** → Loose components (bolts, brackets)
- 🟢 **Green boxes** → Component is healthy
- 🗺️ **Zone Map** → 12 tower sections, each scanned and graded
- 🌡️ **IR Mode** → Infrared to spot thermal hotspots

---

## 📂 What's Inside

```
TelecomSight-5G/
├── main.py               ← Start here. Runs the whole inspection.
├── src/
│   ├── detector.py       ← The "eye doctor" — spots defects
│   ├── classifier.py     ← The "diagnosis" — what kind of defect
│   ├── orbit_planner.py  ← The "pilot" — plans the 360° flight
│   ├── zone_mapper.py    ← The "cartographer" — maps 12 tower zones
│   ├── visualizer.py     ← The "artist" — draws defect overlays
│   ├── hud.py            ← The "dashboard" — orbit progress & stats
│   ├── ir_processor.py   ← The "thermal eye" — infrared processing
│   ├── reporter.py       ← The "secretary" — generates the report
│   └── pipeline.py       ← The "conductor" — connects everything
├── configs/
│   └── default.yaml      ← Settings you can tweak
├── demo/
│   └── telecomsight-5g.html  ← Interactive demo (open in browser!)
└── tests/                ← Making sure nothing is broken
```

---

## 🏗️ The 12 Tower Zones

```
    ┌──────────┐
    │ Top      │  ← Antennas, lightning rods
    │ Antenna  │
    ├──────────┤
    │ Upper    │  ← Upper mast, cable runs
    │ Mast     │
    ├──────────┤
    │ Mid      │  ← Main structure, junction boxes
    │ Section  │
    ├──────────┤
    │ Lower    │  ← Lower mast, power units
    │ Mast     │
    ├──────────┤
    │ Base     │  ← Foundation, guy wires, shelter
    └──────────┘
```

Each zone gets scanned, graded, and color-coded.

---

## 🎯 Built For

[Sky-Drones](https://sky-drones.com/) — whose 5G-connected AIRLink flight computers are already used by large telecom providers for tower monitoring. TelecomSight-5G adds the AI vision layer.

---

## 🌟 The End

And so, the tall tower was never lonely again. Every month, a friendly little drone came to visit, checked every bolt and wire, and made sure the tower stayed strong — keeping everyone's calls connected, happily ever after.

---

<p align="center">
  Built with ❤️ by <a href="https://github.com/SamSon1402">Sameer</a>
</p>
