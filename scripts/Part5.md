Part 5 is "potentially discover previously unrecognised morphological patterns"

Step1: Put all 253 stretches in one table with their measures
- In each of the 9 images, the code traced the membrane along its centre line.
- It then cut that line into pieces about 1 µm long, like cutting a long rope into 1-metre pieces.
- Each piece is one stretch.

Result: 

Each strech was mesured to understand
- waviness
- Bulges
- Branch points 
- Positions (where it is in the image)

Why cut into stretches: a whole membrane can be straight in one place and folded in another. Looking at 1 µm pieces lets us compare local shape and group similar pieces together, so the 253 stretches are the "samples" that k-means groups.

Step2: PCA: squash the measures into 2 numbers per stretch, so you can see them as dots on a plot

- PCA turns the 3 measures for each stretch into 2 numbers, so all 253 stretches fit on one flat plot.
What goes in: 
- each stretch has 3 numbers, its waviness, bulges and branch points. 
- With 3 numbers per stretch, we'd need a 3D plot to see them all at once.

What PCA does:
- Standardise Puts all 3 measures on the same scale.
- Waviness ranges aroun 1.0 - 1.6 while bulges are counted 0, 1, 2..., so without this, one measure would dominate just of its units
- Finds the direction in which the stretches differ the most (PC1), then the next-most (PC2), and keeps those two

What comes out: 
- 2 numbers per stretch (PC1, PC2), which become one dot on a flat plot. Dots close together are stretches with similar shape. Dots far apart are different.

What you'll see in outputs/part5/pca.png:

- a big tight cloud of dots: the 235 ordinary straight stretches
- a few dots far away: the wavy, branching and bulging stretches

Step3: k-means: group similar stretches (try 3–5 groups)
- k-means sorts the 253 stretches into groups of similar shape.
- Pick how many groups you want, k
- Place k "centres" at random among the dots
- Each stretch joins its nearest centre
- Each centre moves to the middle of its group
- Repeat steps 3–4 until nothing changes

Why we need it here:

- k-means places its starting centres randomly. A fixed seed means the groups are the same every time you, Dharun or the judges run the code.
- The same goes for the fake membranes (seed=0), which gives the same wavy line every time, so the tests always check the same thing.

Step4: Make example crops from each group
- the code cuts small pictures out of the TEM images to show what each group actually looks like.

Why we need it: 
- k-means only sees numbers (waviness 1.62, 0 bulges, 0 branches). 
- Numbers can't tell us whether a stretch is a fold, a branch or a drawing mistake. 
- We need to see it. 
- The crops turn each group back into images we can judge.

How a crop is made:

- Pick a few stretches from each group (3 per group, plus some outliers)
- Find where that stretch sits in its image (its centre position)
- Cut a square about 3 µm wide around it from the clean TEM image (not the tinted labelled one)
- Show it twice: left raw, with a 500 nm scale bar; right with the traced outline in red and the stretch circled in yellow


Step5: I look at the crops and name each group (e.g. "straight thin barrier", "branch zone", "bulge")
