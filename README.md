# Mamba with Diffusion

This is the official implementation of Diffusion-based Symbolic Music Generation with Structured State Space Models.

## Environment


* I run my experiments in Python 3.10, with all dependencies managed by Conda.

    ```bash
    conda env create -f env.yml
    ```

* Mamba needs to be downloaded separately
    ```bash  
    pip install mamba_ssm
     ```

## To train the model with GPU

Run the following command:

```bash
python train.py
```

## Dataset

To obtain FolkDB, you can contact the authors via email to request access.
Both MAESTRO and POP909 are open-source datasets, and they can be found on GitHub.

## To generate music

Run the following command:

```bash
python sample.py
```

## Details of the files in this repo
```

├── data                    Stores train, val  data.
│   └── Maestro              
│       ├── train
│       └── val
├── dataset.py              Progress datasets.
├── sample.py               For generating music. 
├── model.py                The SMDIM Architecture.
├── midi_tokenize           Remi tokenize.
├── utils                   Tools
├── music_evaluator         For evaluation music         
└── README.md               Readme

```
