
Part4 : Breaks and Irregularity 

Most published automated work is on the kidney basement membrane, and it measures thickness.
- Wu et al. 2009, semi-automatic basement membrane thickness in kidney EM
- Rangayyan et al. 2009, active contours for the glomerular basement membrane
- Curti et al. 2025, active semi-supervised learning for glomerular basement membrane thickness


Automatic detection of breaks and finding patterns in lung tissue look less covered. 

Step1: Building a fake membrane with gaps we already know (synthetic.py)

- Gaps in nm , pixel_size_nm = 10, seed =0
- Approch - numpy and metplotlib is used 
- Created a gaps with 100, 300 and 600 nm

Result: 
- Curved band with 60 nm thick
- 3 Gaps at about x = 100, 210, and 340
- Gap sizes are about 10, 30 , 58 px wide. At 10 nm per pixel, that's ≈ 100, 300 and 600 nm
The red lines are placed by distance along the curve, not straight across, so they sit a pixel or two off from the gap edges. It doesn't affect the mask

What happens:

- Makes an empty black image, 5000 × 2000 nm
- Draws a wavy centre line by adding 4 gentle sine waves (the seed makes it the same wave every time)
- Measures distance along the wavy line, like a tape measure following the curve
- Picks gap positions spaced evenly along the line and records where each one starts and how long it is. These are the "true answers"
- Colours everything within 30 nm of the centre line white. That's the membrane
- Blacks out the columns inside each gap



Step2: The gap finder (Continuity.py)

- Find gaps (mask, pixel size in nm and max gap in nm =2000)
- Find the gaps in the membrane mask without being told where they are and measure it in nm

Approach: 
- Skeltonize the mask with scikit-image, 
- Join the staircase bits (The code thickeness it by 1 pixel so those tiny breaks join up, but real gaps)
- Label the pieces ( 3 gaps means 4 pieces)
- Find the endpoints of each seperate skeleton piece 
- Pair up the endpoints from different pieces that are closer than max_gapnm
- Fix the length measuring a gap from the actual pavement edge, not from centre line's end
- Return a list of gaps, each with its length in nm and the x, y of its midpoint
- Then add tests/test_continuity.py that uses make_membrane with gaps of 100, 300 and 600 nm and checks that find_gaps finds exactly 3 gap, seach within 30 nm of the true length


uv run pytest -v

Part 4 status

Piece	                                                                Status

Gap finder: finds gaps, measures length in nm	                        ✅ Done, tested on fake membranes (within ~10 nm)
Direction check: no pairing across a cell	                            ✅ Done, tested
Bulge and branch clean-up	                                            ✅ Done, tested (ready for Dharun's masks)
Expert labels for 22 real gaps	                                        ✅ Done (labels/gap_labels.csv)
Irregularity measures: waviness, mask width, bulges, branch points	    ✅ Done, tested, staircase bias fixed
Run on all 9 real masks with figures	                                ✅ Done (outputs/real_gaps/)
One command that runs all of Part 4 on any set of masks	                ❌ Not yet
Real-break check from the image	                                        ⏸ Waiting for Dharun's masks, as we decided
Gap density (gaps per µm) in a summary	                                ❌ Easy, goes in the wrap-up

