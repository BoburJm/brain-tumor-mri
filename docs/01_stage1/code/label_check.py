import sys, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
root = sys.argv[1]
o = pd.read_csv("out/orientation_sample_labels.csv")
NAME = {"glioma_tumor": "Glioma", "meningioma_tumor": "Meningioma", "pituitary_tumor": "Pituitary tumor", "no_tumor": "No tumor"}
CT = {1, 10, 13, 17, 42, 45}
with PdfPages("deliver/orientation_label_check.pdf") as pdf:
    for c in ["glioma_tumor", "meningioma_tumor", "pituitary_tumor", "no_tumor"]:
        t = o[o.label == c].sort_values("k")
        fig, axes = plt.subplots(6, 8, figsize=(11.7, 9.6))
        for ax, r in zip(axes.ravel(), t.itertuples()):
            ax.imshow(cv2.resize(cv2.imread(f"{root}/{r.path}", 0), (220, 220)), cmap="gray"); ax.axis("off")
            tag = "  (CT?)" if (c == "no_tumor" and r.k in CT) else ""
            ax.set_title(f"{r.k}: {r.plane}{tag}", fontsize=8.5, pad=2)
        fig.suptitle(f"{NAME[c]} - 48 sampled images with the assigned acquisition plane", fontsize=12, y=0.995)
        plt.subplots_adjust(wspace=0.03, hspace=0.16, left=0.005, right=0.995, top=0.955, bottom=0.005)
        pdf.savefig(fig, dpi=110); plt.close()
