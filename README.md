## Overview
> It's not perfect and can make errors

- Install the Required Libary by running `install.bat`

- Then run `prase.py` it automaticlly goes through all the pictures in the folder called `images`
 
- and lastly run `result.py` to prase the JSON file and get potential results

## Flow
Initialize – Load dependencies, settings, and prepare the required folders.

Monitor Folder – Find supported astronomical images in the images folder and sort them by time.

Check Stability – Ensure images are fully copied before processing.

Load Image – Read the image data and convert it into a format suitable for analysis.

Detect Sources – Divide large images into tiles, subtract background noise, and detect stars using SEP. Measure their brightness, position, and SNR.

Compare Images – Align consecutive images and match stars by their positions to identify changes in brightness.

Find Candidates – Detect stars that suddenly brighten or new light sources that were not previously visible.

Confirm Candidates – Track potential candidates across multiple images to filter out noise and false detections.

Save Results – Store detected sources, candidates, and image information in output.json.

Rank Results – Score candidates based on SNR, brightness increase, shape, and detection type. Rank images by their strongest candidates.

Export Results – Copy the highest-ranked images into results and save the complete ranking.

Repeat – Continue until all available images have been processed.
