# BOWLSENSE — COMPLETE SYSTEM AUDIT, MERGER, REBUILD & ACCURACY UPGRADE
## Master Execution Prompt for Autonomous Coding Agent

You are acting as a **Senior Software Architect, Computer Vision Engineer, Machine Learning Engineer, Cricket Biomechanics Specialist, QA Engineer, and Professional UI/UX Designer.**

Your task is to transform my existing CricketBowler AI project into a professional, reliable, feature-complete cricket bowling analysis platform called **BOWLSENSE**.

This is an execution task, not a planning exercise. You must inspect the codebases, identify problems, make architectural decisions, implement improvements, test the system, and deliver a working application.

Do not stop after generating a technical plan.

---

# 1. PROJECT LOCATIONS

There are two existing projects:

**Project A — My primary project**

Locate the primary project in the current workspace. Inspect the existing project structure and identify its actual root directory before modifying anything.

**Project B — Reference project (Bowlsense)**

`C:\dev\alt\bowlsense-main`

Project B has a smaller implementation and lower analysis accuracy, but I particularly like its overall application structure, navigation, menus, workflows, and system organization.

## Merger requirements

Thoroughly inspect both projects before making changes.

Compare every major component:

- Application architecture
- Dashboard
- Navigation and menus
- Video processing
- Bowler detection and selection
- Pose estimation
- Bowling-arm identification
- Delivery segmentation
- Release-point detection
- Joint-angle calculations
- Bowling legality analysis
- Session management
- Analytics
- Comparison system
- Coach feedback
- Model management
- Reports
- Settings
- UI components
- Error handling
- Performance

For each component, decide which implementation is better.

Use the strongest implementation from either project.

**Important rules:**

1. Preserve every genuinely useful feature from my primary project.
2. Adopt the better navigation, menus, workflows, and application structure from Project B.
3. Do not blindly copy Project B's weaker analysis algorithms.
4. Do not remove useful functionality simply to simplify the code.
5. Integrate compatible components properly rather than creating two disconnected applications.
6. Eliminate duplicate implementations and inconsistent data structures.
7. Preserve existing user data, session records, and configurations.
8. Keep the existing Video Lab completely unchanged in functionality and appearance. Do not redesign, restructure, or break it. Only fix a critical integration issue if absolutely necessary.

Create a clear integration architecture and implement it.

---

# 2. FIRST PRIORITY: COMPLETE CODEBASE AUDIT

Before modifying anything, inspect the entire application.

Do not assume the bugs I reported are the only bugs.

Investigate:

- Broken imports
- Missing dependencies
- Incompatible library versions
- Incorrect model loading
- Incorrect tensor dimensions
- Incorrect coordinate transformations
- Frame-index mismatches
- FPS and timestamp errors
- Incorrect angle calculations
- Wrong coordinate systems
- Incorrect left/right identification
- Incorrect bowling-arm identification
- Incorrect player tracking
- Incorrect delivery segmentation
- Incorrect release detection
- Invalid thresholds
- Hardcoded outputs
- Placeholder metrics
- Fake confidence scores
- Unused functions
- Duplicate calculations
- Database inconsistencies
- State-management problems
- Asynchronous processing errors
- Memory leaks
- GPU/CPU compatibility problems
- Broken session persistence
- UI components displaying stale results
- Exceptions that are silently swallowed

Trace the complete data pipeline from video upload to final analytics.

Create an internal issue list, prioritize critical failures, and fix them systematically.

Do not merely hide error messages or add fallback values to make the UI appear functional.

Fix the underlying causes.

---

# 3. FIX BOWLER DETECTION AND SELECTION

This is one of the most important problems.

Currently, the system asks the user to select the bowler. After selection, it displays an analyzing state, fails, and asks for selection again.

Find the exact cause.

Investigate:

- Player detection IDs
- Tracking ID consistency
- Detection-to-tracking mapping
- Frame indexing
- Player metadata
- Session state
- Selected player persistence
- Backend/frontend communication
- Analysis initialization
- API response handling
- State reset logic

Implement a reliable bowler identification system.

## Automatic bowler identification

Use multiple signals:

1. Movement and velocity patterns.
2. Position relative to the pitch.
3. Bowling run-up trajectory.
4. Approach toward the delivery crease.
5. Bowling-arm movement.
6. Delivery-stride detection.
7. Repeated delivery patterns across the video.

Do not assume that the fastest-moving person is automatically the bowler.

Other players, fielders, and the batter can also move quickly.

Use a confidence-based candidate ranking system.

## Manual selection

If automatic identification is uncertain:

- Display detected player candidates.
- Show representative video frames.
- Display player IDs and tracking information.
- Let the user select the correct bowler.
- Save the selection persistently.
- Continue analysis using that selection.
- Never ask for selection again unless the selected track becomes invalid.

After manual selection, the backend must receive and retain the correct player identifier.

The selection process must work end-to-end.

## Tracking improvements

Investigate suitable tracking approaches such as:

- ByteTrack
- BoT-SORT
- Ultralytics tracking
- Appearance-based ReID where appropriate

Select the best practical solution based on accuracy, speed, and hardware requirements.

Prevent tracking-ID switches from corrupting bowling analysis.

---

# 4. REBUILD THE BOWLING ANALYSIS ENGINE

The analysis engine must become reliable, modular, and scientifically defensible.

Do not calculate every metric from arbitrary keypoints.

Implement separate, testable modules for:

1. Video preprocessing
2. Player detection
3. Player tracking
4. Bowler identification
5. Pose estimation
6. Bowling-arm identification
7. Delivery segmentation
8. Front-foot contact detection
9. Back-foot contact detection
10. Ball release detection
11. Joint-angle calculation
12. Temporal movement analysis
13. Bowling legality analysis
14. Performance scoring
15. Session analytics

Every module must have clear inputs, outputs, validation, and error handling.

## 4.1 Pose estimation

Evaluate the existing pose model before replacing it.

Consider stronger models when they provide measurable benefits:

- YOLO11 Pose
- Newer Ultralytics pose models
- RTMPose
- ViTPose
- Other suitable human-pose estimation architectures

Choose models based on actual benchmarking, not model size or marketing claims.

Use higher-resolution inference where useful.

Support GPU acceleration and CPU fallback.

Account for:

- Occlusion
- Motion blur
- Camera angle
- Low resolution
- Multiple people
- Missing keypoints
- Confidence thresholds
- Temporal instability

Do not silently interpolate unreliable keypoints and present them as real observations.

Clearly identify estimated, interpolated, and directly detected measurements.

## 4.2 Bowling-arm identification

The system frequently identifies the wrong bowling arm.

Fix this using:

- Shoulder movement
- Elbow movement
- Wrist trajectory
- Temporal arm activity
- Arm elevation
- Run-up and delivery phase information
- Repeated observations across frames

Identify right-arm and left-arm bowling correctly.

Do not decide using a single frame.

When evidence is insufficient, return UNKNOWN instead of guessing.

## 4.3 Delivery phase detection

Implement a proper temporal state machine.

Identify:

1. Run-up
2. Pre-delivery
3. Back-foot contact
4. Delivery stride
5. Front-foot contact
6. Bowling-arm acceleration
7. Ball release
8. Follow-through

Use temporal consistency and relevant pose information.

Prevent incorrect phase ordering.

Store timestamps and frame indices for every detected phase.

---

# 5. BALL RELEASE DETECTION

Release-point detection is currently unreliable.

Build a dedicated release-detection module.

Use available visual evidence:

- Ball detection
- Ball trajectory
- Ball separation from the hand
- Wrist position
- Hand movement
- Arm acceleration
- Temporal continuity

If the ball is too small or invisible, use a clearly labeled estimated release window based on available evidence.

Never claim an exact ball-release frame when the video does not support it.

For every release event, store:

- Frame number
- Timestamp
- Ball coordinates, if detected
- Wrist coordinates
- Shoulder coordinates
- Elbow coordinates
- Bowling-arm side
- Detection method
- Confidence
- Reliability status

Allow the user to review and correct the detected release frame.

Use the corrected event consistently throughout subsequent calculations.

---

# 6. ANGLE CALCULATIONS — CRITICAL SCIENTIFIC CORRECTION

There are existing mathematical errors that cause contradictory results.

For example, the system sometimes displays an elbow angle of 170 degrees and labels the delivery illegal, while other times it produces the opposite result.

Fix the mathematical foundation.

## 6.1 Joint-angle calculation

For three points A, B, and C:

\[
\theta =
\cos^{-1}
\left(
\frac{(A-B)\cdot(C-B)}
{|A-B||C-B|}
\right)
\]

Clamp the cosine input to [-1, 1].

Handle zero-length vectors and missing keypoints.

Clearly define whether the result represents:

- Internal joint angle
- Elbow flexion angle
- Elbow extension angle
- Change in elbow angle

Never mix these measurements.

## 6.2 ICC bowling-action regulations

Implement the applicable ICC regulations correctly.

The commonly applicable elbow-extension limit is 15 degrees, measured between the arm's extension at the relevant reference position and its position at ball release.

Important:

- A static elbow angle is not the same as elbow extension.
- An elbow angle of 170 degrees does not automatically mean an illegal action.
- The system must establish the correct reference configuration.
- The measurement must consider the change in elbow extension during the delivery action.
- Camera perspective can significantly distort 2D angles.
- A single monocular 2D video cannot establish an official biomechanical verdict.

Implement the calculation using a documented, consistent convention.

Use 3D estimation or calibrated multi-view analysis where available.

If only 2D data exists, report the measurement as a 2D estimate with limitations.

Do not issue an official illegal-action verdict from unreliable measurements.

## 6.3 Angle validation

Create automated tests for:

- Straight elbow
- Bent elbow
- Known elbow extension
- Left-arm bowling
- Right-arm bowling
- Mirrored camera views
- Missing joints
- Occluded joints
- Noisy keypoints
- Zero-length vectors
- Out-of-range numerical values

The same input must always produce the same result.

Document every formula and threshold.

---

# 7. COMPLETE BOWLING LEGALITY ENGINE

Upgrade the rules engine.

Use a modular rule-based architecture, separated from the computer-vision detection system.

The engine should support:

### Front-foot No-ball

Check the front-foot landing position relative to the popping crease.

The key criterion is whether any part of the grounded front foot is behind the popping crease.

Use calibrated pitch geometry and foot-contact evidence.

Do not simply compare the ankle coordinate with the crease.

### Back-foot No-ball

Check the grounded back foot against the applicable return-crease restrictions.

### High full toss

Detect the ball's height relative to the striker's waist and account for the relevant playing conditions.

### Wide delivery

Estimate the ball trajectory relative to the batter's position and applicable wide guidelines.

### Dangerous short-pitched deliveries

Track short-pitched deliveries and count them across the over.

Use the relevant playing conditions.

### Throwing / illegal bowling action

Evaluate elbow extension over the complete bowling action.

Do not confuse elbow flexion, internal angle, and extension.

### Other applicable rules

Build the rules engine so that additional regulations can be added without rewriting the entire analysis pipeline.

## Legality output

Every rule must return:

- Rule identifier
- Rule version
- Result
- Evidence
- Measurement
- Threshold
- Confidence
- Reliability
- Reason
- Relevant timestamps
- Supporting frames

Use these outcomes:

- LEGAL
- ILLEGAL
- POSSIBLE_VIOLATION
- INCONCLUSIVE
- NOT_DETECTABLE

Do not force every delivery into a legal/illegal binary classification.

## Strict rule

Use the applicable ICC/MCC Laws and competition-specific playing conditions.

Do not mix different rule versions.

Keep the rules configurable and document the selected rule set.

---

# 8. ELIMINATE FAKE METRICS AND PERMANENT ZERO VALUES

Several features always display zero, regardless of the uploaded video.

Investigate every metric across the application.

For each metric, determine:

1. Is it calculated?
2. Is its calculation correct?
3. Is it connected to the actual video?
4. Is it persisted?
5. Is it displayed using the latest session data?
6. Is it supported by available footage?

If a metric is hardcoded, remove the hardcoding and implement the actual calculation.

If it cannot be reliably detected from ordinary video:

- Display NOT AVAILABLE.
- Explain what additional data is required.
- Do not display zero as a substitute.
- Do not fabricate a result.

Remove unsupported features from the active analysis interface if they cannot be implemented honestly.

Do not remove useful features that can be implemented properly.

## Data integrity

All displayed values must come from actual session analysis.

No fabricated:

- Accuracy percentages
- Model performance
- Confidence values
- Player statistics
- Bowling speeds
- Injury predictions
- Legal/illegal classifications
- Performance improvements

---

# 9. MODEL MANAGEMENT AND REAL ACCURACY REPORTING

Completely improve the Model section.

Show actual model information.

For every model, display:

- Model name
- Architecture
- Version
- Model weights
- Input resolution
- Device used
- Inference time
- FPS
- Memory usage where measurable
- Number of detections
- Number of valid pose observations
- Keypoint visibility statistics
- Actual validation metrics

Where ground-truth labels exist, calculate appropriate metrics:

- Precision
- Recall
- F1-score
- mAP where applicable
- MAE for numerical measurements
- RMSE where applicable
- Detection error rates

Do not display a model accuracy percentage unless it has been measured against an appropriate labeled validation dataset.

Distinguish:

- Training metrics
- Validation metrics
- Test metrics
- Runtime confidence
- Pose visibility
- Measurement reliability

These are different things.

Never label YOLO detection confidence as overall model accuracy.

If no validation dataset exists, explicitly show:

**Not evaluated — validation dataset required.**

Build a proper evaluation framework so real performance can be measured later.

---

# 10. SESSION MANAGEMENT AND ANALYTICS

Every session must contain real, traceable data.

Store:

- Session ID
- Athlete ID
- Video metadata
- Analysis configuration
- Model versions
- Rule-set version
- Detected deliveries
- Phase timestamps
- Pose measurements
- Angle measurements
- Legality results
- Performance metrics
- Confidence and reliability
- User corrections
- Analysis errors

Ensure session persistence works.

Do not lose the selected bowler or analysis results when navigating between pages.

Prevent duplicate sessions and incomplete session records.

Use consistent data schemas throughout the backend and frontend.

---

# 11. REBUILD THE SESSION COMPARISON PAGE

The existing comparison page must become a proper two-session comparison system.

It must support TWO comparison modes.

## Mode A: Session vs Standard Session

Compare a selected athlete session against a configurable standard/reference session.

The standard may be:

- A verified benchmark
- A coach-defined reference
- An athlete's selected best session
- A predefined technical reference

Clearly identify the source of the standard.

Never invent professional benchmark values.

## Mode B: Session vs Session

Allow the user to select two actual sessions.

Display:

**LEFT SIDE: SESSION A**

**RIGHT SIDE: SESSION B**

Both sessions must be independently selectable.

## Comparison interface

At the top, create a professional dual-video studio.

Show both videos side by side.

Synchronize playback where possible.

Support:

- Play/pause
- Timeline
- Frame navigation
- Playback speed
- Side-by-side pose overlays
- Release-frame comparison
- Phase-by-phase comparison
- Angle visualization
- Key-event markers

Preserve the original videos and timestamps.

## Metrics comparison

Compare all available metrics:

- Run-up duration
- Delivery-stride duration
- Front-foot position
- Back-foot position
- Release point
- Elbow extension estimate
- Shoulder angle
- Hip angle
- Knee angle
- Wrist position
- Trunk lean
- Follow-through
- Bowling consistency
- Detected legality issues
- Measurement reliability

Only compare metrics available in both sessions.

Display unavailable measurements honestly.

## Improvement analysis

Calculate:

- Absolute difference
- Percentage difference where mathematically meaningful
- Direction of change
- Improved metrics
- Declined metrics
- Unchanged metrics
- Inconclusive metrics

Do not automatically assume a larger angle or higher score is better.

Use metric-specific interpretation.

## Automatic AI coach review

Generate a comparison report using actual measurements.

The coach must explain:

1. What improved.
2. What declined.
3. What remained consistent.
4. Which technical changes matter.
5. Which differences may be measurement noise.
6. Which areas deserve attention.
7. Recommended drills.
8. Priorities for the next training session.

Every recommendation must reference actual session evidence.

Never invent improvements.

---

# 12. PROFESSIONAL UI/UX REDESIGN

The current interface looks unfinished and cheap.

Completely redesign the application, except the existing Video Lab, which must remain unchanged.

The result should look like a professionally designed sports-performance analytics platform.

Take inspiration from premium sports technology, professional analytics dashboards, modern SaaS applications, and high-end video analysis software.

## Visual direction

Use a sophisticated visual system:

- Premium dark interface
- Restrained glassmorphism
- Subtle gradients
- Refined typography
- Consistent spacing
- Professional data visualization
- Clean layouts
- Strong visual hierarchy
- Smooth transitions
- Functional micro-interactions
- High-quality icons
- Responsive layouts

Avoid excessive glass effects.

Avoid generic AI-generated dashboard aesthetics.

Do not use random gradients, unnecessary glowing effects, cartoon-style graphics, or oversized decorative elements.

## Replace cheap skeleton graphics

Remove low-quality cartoon-like skeleton illustrations.

Use professional alternatives:

- High-quality pose overlays on real video
- Clean anatomical visualization where scientifically supported
- Animated joint markers
- Accurate angle indicators
- Trajectory visualization
- Phase timelines
- Real-time tracking overlays

Any animation must represent actual data.

Do not animate fake measurements.

## Navigation

Integrate the strongest navigation and menu structure from the reference project.

Make the application easy to navigate.

Create consistent layouts across:

- Dashboard
- Analysis
- Sessions
- Comparison
- Analytics
- Coach
- Models
- Reports
- Settings

## Interactions

Implement meaningful:

- Hover states
- Loading states
- Progress indicators
- Transitions
- Animated charts
- Video controls
- Tooltips
- Expandable technical details
- Error states
- Empty states

Animations must not slow down analysis or compromise usability.

Use a consistent component and design-token system.

---

# 13. PERFORMANCE AND HARDWARE OPTIMIZATION

The application must work on ordinary Windows laptops while taking advantage of stronger hardware when available.

Implement:

- Automatic CUDA detection
- CPU fallback
- Configurable inference resolution
- Frame sampling
- Batch processing where beneficial
- Model caching
- Video preprocessing
- Memory management
- Background processing
- Progress reporting
- Cancellation support
- Safe recovery from failed analysis

Avoid loading multiple large models simultaneously unless necessary.

Benchmark alternative models before adopting them.

Do not install large models simply because they are newer.

Prioritize measurable improvements in accuracy and reliability.

---

# 14. TESTING AND QUALITY ASSURANCE

Do not consider the project complete just because the application launches.

Create and execute a comprehensive test suite.

## Unit tests

Test:

- Geometry
- Joint-angle calculations
- Elbow-extension calculations
- Coordinate transformations
- Foot-position calculations
- Phase transitions
- Release detection
- Rule evaluation
- Confidence handling
- Session persistence

## Integration tests

Test:

- Video upload
- Player detection
- Bowler selection
- Manual selection persistence
- Analysis initialization
- Video processing
- Result generation
- Session saving
- Session reopening
- Comparison between sessions
- Comparison against standards
- Coach report generation

## UI tests

Test:

- Navigation
- Forms
- Video controls
- Session selection
- Comparison selection
- Error messages
- Loading states
- Responsive layouts

## Regression tests

Verify that existing working features remain functional.

Especially preserve the Video Lab.

## Real-world testing

Use available cricket videos.

Test:

- Right-arm bowling
- Left-arm bowling
- Different camera angles
- Different resolutions
- Multiple players
- Partial occlusion
- Motion blur
- Poor lighting
- Multiple deliveries
- Videos without visible ball release

Do not fabricate test results.

If a test cannot be executed, report it as NOT RUN.

---

# 15. DEVELOPMENT EXECUTION RULES

Follow this order.

### Phase 1: Inspect

- Identify both project roots.
- Inspect their complete architecture.
- Identify dependencies and versions.
- Understand the current analysis pipeline.
- Identify all critical bugs.
- Determine which project has the better implementation for each module.

### Phase 2: Architecture and integration

- Establish a unified architecture.
- Select the better implementation of every component.
- Preserve primary-project functionality.
- Integrate the reference project's stronger workflows and UI structure.
- Protect the Video Lab.

### Phase 3: Core bug fixes

Fix:

- Bowler selection
- Player tracking
- Bowling-arm identification
- Release detection
- Angle calculations
- Illegal-delivery detection
- Session state
- Data persistence

### Phase 4: Accuracy improvements

- Benchmark pose models.
- Improve temporal analysis.
- Improve confidence handling.
- Implement proper validation.
- Implement the rules engine.
- Remove unsupported metrics.

### Phase 5: Comparison system

Build both comparison modes, synchronized video analysis, metric comparisons, and automatic coach reports.

### Phase 6: UI redesign

Complete the professional redesign across the application except Video Lab.

### Phase 7: Testing

Run the full available test suite.

Fix regressions and integration problems.

### Phase 8: Final verification

Launch the application and verify the main workflows.

Provide a final report.

---

# 16. NON-NEGOTIABLE RULES

1. Do not stop at planning.
2. Do not ask me to approve every implementation decision.
3. Do not repeatedly ask questions when the codebase already contains the necessary information.
4. Do not waste time explaining every small action.
5. Do not repeatedly inspect the same files without a reason.
6. Do not get stuck in repetitive debugging loops.
7. Do not make unnecessary architectural changes.
8. Do not delete working functionality.
9. Do not change the existing Video Lab.
10. Do not create fake metrics or placeholder analysis results.
11. Do not claim a feature works without testing it.
12. Do not claim improved accuracy without measured evidence.
13. Do not suppress errors to make the interface appear functional.
14. Do not make unsupported cricket-law interpretations.
15. Do not compromise mathematical correctness for a visually attractive result.
16. Prefer reliable, reproducible calculations over speculative AI predictions.
17. Keep code modular, readable, documented, and maintainable.
18. Use the available hardware intelligently.
19. Do not unnecessarily increase model size or inference costs.
20. Finish as much of the complete implementation as the environment and available time permit.

If a feature cannot be reliably implemented using the available footage or hardware, implement an honest fallback and document the limitation rather than pretending it works.

---

# 17. FINAL DELIVERABLE

When finished, provide a concise but complete implementation report containing:

### A. Project merger
- Which components were taken from Project A.
- Which components were taken from Project B.
- What was rewritten.
- What was preserved.

### B. Critical bugs fixed
List the actual root causes and corresponding fixes.

### C. Accuracy improvements
- Models used
- Model versions
- Benchmark results
- Validation dataset
- Measured performance
- Remaining limitations

### D. Features implemented
List completed and partially completed features.

### E. Comparison system
Explain both comparison modes and coach review functionality.

### F. UI redesign
Summarize the new interface and major changes.

### G. Testing
Report actual test counts:

- Passed
- Failed
- Skipped
- Not run

### H. Remaining problems
List anything that could not be completed and why.

### I. How to run
Provide exact commands to install dependencies, activate the environment, launch the application, and run tests.

### J. Final status
Clearly distinguish:

- COMPLETED AND VERIFIED
- IMPLEMENTED BUT NOT FULLY VERIFIED
- PARTIALLY IMPLEMENTED
- NOT IMPLEMENTED

**Final objective:**

Build BOWLSENSE into a genuinely useful, professional cricket bowling analysis platform with reliable computer vision, scientifically defensible biomechanics, accurate rule-based legality checks, meaningful session comparisons, and a premium user experience.

I want a working product, not a collection of attractive screens, hardcoded statistics, or impressive-looking but unreliable AI predictions.

**Inspect both projects, make the decisions, execute the implementation, test it, fix the problems, and deliver the strongest possible result in this session.**