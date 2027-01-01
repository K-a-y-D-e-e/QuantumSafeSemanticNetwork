# Data

JIGSAWS is not distributed with this repository. Request it from the
[official page](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/)
and follow its terms of use. Never commit it: git ignores everything else in this folder.

The loader searches recursively for `*kinematics/AllGestures/*.txt`, so the
archives can be extracted here as they are:

```
data/
  Knot_Tying/Knot_Tying/kinematics/AllGestures/Knot_Tying_B001.txt
  Needle_Passing/...
  Suturing/...
```

Check the setup with `python scripts/check_data.py`.
