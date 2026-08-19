"""SUPERSEDED by 03c_crop_label.py. Kept only as a tombstone.

This tool assumed the crops already existed and only added a 1-5 score. That
stopped being true once automatic segmentation was abandoned for the INR
scenes: cropping and labelling now happen in the same pass, because the
marginal cost of drawing a box on an image you are already looking at is
almost zero.

It is disabled rather than deleted because it is actively dangerous. It writes
the SAME file, hand_labels.csv, with a DIFFERENT schema (file,severity instead
of split,src,dst,score,quad,mode) and opens it in "w" mode - so running it
would silently truncate an entire crop+label session.
"""
import sys

MSG = """
label_tool.py is superseded and disabled.

  use:  python scripts/03c_crop_label.py damaged_inr_eval --limit 220

It crops AND labels in one pass and writes the schema 07_eval.py expects.
Running this old script would overwrite hand_labels.csv and destroy that work.
"""

if __name__ == "__main__":
    sys.exit(MSG)
