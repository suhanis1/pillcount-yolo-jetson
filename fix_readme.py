p = "README.md"
s = open(p).read()
s = s.replace("--slot morning --image outputs/webcam_test.jpg --weights models/best.pt --method rule",
              "--slot morning --image sample_images/test2.jpg --weights models/best.pt --method rule")
old_start = "On `outputs/webcam_test.jpg` the detector found 2 pills"
i = s.index(old_start)
j = s.index("`results/annotated_webcam_test.jpg`.", i) + len("`results/annotated_webcam_test.jpg`.")
new = ("`outputs/webcam_test.jpg` is a test frame from the Jetson webcam and does not contain any pills, so on the Jetson "
       "I used it only to check that the whole pipeline runs (container, GPU, webcam, detector and Rule 4). "
       "The detector still returned two false detections on it, so this frame checks that the pipeline runs, not that counting is accurate. "
       "For counting accuracy I use the tray photos in `sample_images/`.")
s = s[:i] + new + s[j:]
s = s.replace("are the ones dated 2026-12-08", "are the ones dated December 2026")
open(p, "w").write(s)
print("ok")
