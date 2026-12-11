## Overview
> It's not perfect and can make errors

- Install the Required Libary by running `install.bat`

- Then run `prase.py` it automaticlly goes through all the pictures in the folder called `images`
 
- and lastly run `result.py` to prase the JSON file and get potential results

## Flow
1. Initialize – Load dependencies, settings, and create the image folder.

2. Monitor Folder – Continuously scan the images folder for new or modified images.

3. Check Stability – Make sure an image has finished copying before processing it.

4. Load Image – Read astronomical images (FITS, JPG, PNG, etc.).

5. Detect Sources – Find stars and other bright objects using background subtraction and source detection.

6. Compare Images – Align the current image with the previous one and compare detected stars.

7. Find Candidates – Identify unusually brightened stars or completely new light sources.

8. Confirm Candidates – Track candidates across multiple images to reduce false detections.

9. Save Results – Store detected sources, candidates, and image information in output.json.

10. Repeat – Continue monitoring for new images automatically.
