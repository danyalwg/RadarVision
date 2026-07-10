# RADIal Dataset Placement

The full RADIal dataset is not stored in this GitHub repository because the local processed copy is approximately 142 GB.

Download the dataset from the official Valeo AI RADIal project:

- Project repository: https://github.com/valeoai/RADIal
- Official download instructions: https://github.com/valeoai/RADIal#download-instructions
- Dataset download folder, hosted online by the RADIal maintainers: https://drive.google.com/drive/folders/1R0mIejMU37e_KfJcO3PDH5WCc24UmBol

After downloading and extracting the ready-to-use dataset, place it here:

```text
data/RADIal/
```

Expected local structure:

```text
data/RADIal/
|-- labels.csv
|-- labels_CVPR.csv
|-- camera/
|-- laser_PCL/
|-- radar_FFT/
|-- radar_Freespace/
`-- radar_PCL/
```

The labels files are included in this repository for reference, but the camera, radar, laser, and generated tensor folders must be restored from the official dataset download.
