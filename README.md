# Online Shoppers Purchase Prediction

Capstone 1 project for the [Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) (DataTalks.Club, 2026 cohort).

## Problem description

An online store wants to know, while a visitor is still browsing, how likely that session is to end in a purchase.

Most sessions on an e-commerce site end without buying anything. If the store can score each live session, it can act on the ones that are likely to convert but still hesitating: show a chat offer, a discount or free-shipping banner, or simply avoid interrupting visitors who are going to buy anyway.

This project trains a binary classifier on browsing statistics from past sessions (pages visited, time on each page type, month, visitor type, traffic source and more) and predicts the probability that a session ends with a transaction (`Revenue = True`).

**How the model is used:** the model runs as a web service. The website backend sends the current session's statistics as JSON to the `/predict` endpoint and gets back a purchase probability and a yes/no decision, which it can use to decide whether to show an offer.

**How good it is:** the model is measured with ROC AUC, which says how well it ranks the sessions that buy above the ones that don't (0.5 is a coin toss, 1 is perfect). The final model scores **0.765** on sessions it had never seen, and the sessions it flags buy about twice as often as the average one.

## Dataset

- **Name:** Online Shoppers Purchasing Intention Dataset
- **Source:** [UCI Machine Learning Repository, dataset 468](https://archive.ics.uci.edu/dataset/468)
- **Size:** 12,330 sessions, 17 features and the target `Revenue`
- **Target balance:** 10,422 sessions without a purchase and 1,908 with one (about 15.5% positive), so the classes are imbalanced
- **Missing values:** none, according to the UCI page
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Citation:** Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

Each row is one session. The sessions cover one year, and each belongs to a different user.

| Feature | Description |
| --- | --- |
| `Administrative`, `Informational`, `ProductRelated` | Number of pages of each type visited in the session |
| `Administrative_Duration`, `Informational_Duration`, `ProductRelated_Duration` | Time spent on each page type |
| `BounceRates`, `ExitRates`, `PageValues` | Google Analytics metrics for the pages visited (left out of the model, see section 4.5 of the notebook) |
| `SpecialDay` | Closeness of the visit to a special day such as Mother's Day or Valentine's Day |
| `Month`, `Weekend` | When the session happened |
| `OperatingSystems`, `Browser`, `Region`, `TrafficType` | Encoded technical and traffic-source information |
| `VisitorType` | Returning or new visitor |
| `Revenue` | **Target:** whether the session ended in a purchase |

### Getting the data

The CSV is small (about 1 MB), so it is committed to this repository in `data/online_shoppers_intention.csv`.

To download it again from the official source:

```bash
uv run python download_data.py
```

The script downloads the ZIP file from the UCI repository and extracts `online_shoppers_intention.csv` into `data/`.

Manual alternative: open the [UCI dataset page](https://archive.ics.uci.edu/dataset/468), click **Download**, unzip the file and place `online_shoppers_intention.csv` in the `data/` folder.

## Project structure

```mermaid
flowchart LR
    csv[("Past sessions<br/>(CSV)")] --> notebook["notebook.ipynb<br/>analysis and model choice"]
    csv --> train["train.py"]
    notebook -- "features and<br/>parameters" --> train
    train --> model["model.bin"]
    model --> service["predict.py<br/>web service"]
    store["Store website"] -- "current session" --> service
    service -- "purchase probability,<br/>yes or no" --> store
```

```
.
├── README.md
├── pyproject.toml          # dependencies (managed with uv)
├── uv.lock                 # exact versions, created by `uv sync`
├── .python-version         # Python version used by uv
├── download_data.py        # downloads the dataset from UCI
├── data/
│   └── online_shoppers_intention.csv
├── notebook.ipynb          # data preparation, EDA, model selection and tuning
├── train.py                # trains the final model and saves it to model.bin
├── predict.py              # FastAPI service that loads the model and serves /predict
├── Dockerfile              # container for the prediction service
├── k8s/
│   ├── deployment.yaml     # runs two copies of the container on Kubernetes
│   └── service.yaml        # gives the copies one address
├── tests/                  # checks of the model, the service and the download
└── images/                 # screenshot shown in this README
```

## How to run

### 1. Set up the environment

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and the virtual environment.

```bash
# install uv (Linux / macOS); see the uv docs for Windows
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env      # so that this terminal finds uv

# clone the repository and enter it
git clone https://github.com/mannuscripts/online-shoppers-data.git
cd online-shoppers-data

# create the virtual environment in .venv and install all dependencies
uv sync
```

`uv sync` creates the virtual environment in `.venv/` and installs the exact versions from `uv.lock`. To activate it:

```bash
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows
```

Or skip activation and prefix commands with `uv run`.

### 2. Run the notebook

```bash
uv run jupyter notebook notebook.ipynb
```

### 3. Train the final model

```bash
uv run python train.py
```

It trains the random forest chosen in the notebook on 80% of the sessions, measures it on the other 20% and saves it to `model.bin`. It takes a few seconds:

```
Trained on 9,864 sessions
ROC AUC on 2,466 test sessions: 0.765
Saved model.bin
```

### 4. Run the prediction service locally

This step needs the `model.bin` created in step 3.

```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 9696
```

Example request, with a real session from the test set:

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{
    "administrative": 3, "administrative_duration": 40,
    "informational": 0, "informational_duration": 0,
    "productrelated": 24, "productrelated_duration": 3830,
    "specialday": 0, "month": "Nov", "visitortype": "New_Visitor", "weekend": false,
    "operatingsystems": 1, "browser": 1, "region": 7, "traffictype": 8
  }'
```

Answer:

```json
{"purchase_probability": 0.5276229578038448, "purchase": true}
```

`purchase` is `true` when the probability is 0.20 or more, the threshold chosen in the notebook. This session did end in a purchase.

No `curl`, or using Windows PowerShell? Open http://localhost:9696/docs, expand `/predict` and click **Try it out** and **Execute**: the same example is already filled in.

The fields are the features of the table above in lower case, without the three Google Analytics metrics. All of them are required. A wrong name or value is refused with a 422 error that says which field to fix, for example `"month": "Jun"` instead of `"June"`, as the dataset writes it.

The numeric codes (`operatingsystems`, `browser`, `region` and `traffictype`) are the exception. A new browser or traffic source can appear at any time, so a code that is not in the dataset is accepted, and the model ignores it.

`GET /health` answers `{"status": "ok"}` while the service is up.

### 5. Run with Docker

The image installs the dependencies and trains its own model, so this works right after cloning, without the steps above. Docker has to be running.

```bash
docker build -t online-shoppers .
docker run -it --rm -p 9696:9696 online-shoppers
```

Then send the same request as in step 4.

### 6. Deploy to Kubernetes

The files in `k8s/` run the service on a Kubernetes cluster, as two copies of the container behind one address. A copy only gets requests while `/health` answers, and a copy that hangs is restarted.

These steps use [kind](https://kind.sigs.k8s.io/), the tool from the course. It creates a cluster inside Docker, so there is nothing to pay and no cloud account to set up. You need Docker running, plus [kubectl](https://kubernetes.io/docs/tasks/tools/) and [kind](https://kind.sigs.k8s.io/docs/user/quick-start/#installation). If the service from step 4 or 5 is still running, stop it first, because it uses the same port.

```bash
# create a local cluster
kind create cluster --name online-shoppers

# build the image and load it into the cluster
docker build -t online-shoppers:v1 .
kind load docker-image online-shoppers:v1 --name online-shoppers

# start the service and wait until both copies are ready
kubectl apply -f k8s/
kubectl rollout status deployment/online-shoppers

# open the service on this computer (keep this command running)
kubectl port-forward service/online-shoppers 9696
```

Then, in another terminal, send the same request as in step 4. This is the test on the cluster: both copies are running, the service answers, and the log shows which copy got the request.

![Terminal with the two copies of the service running on Kubernetes, the answer to the request and the log line of the copy that answered it](images/kubernetes.png)

To delete the cluster with everything in it:

```bash
kind delete cluster --name online-shoppers
```

### 7. Run the tests

```bash
uv run pytest
```

This takes a few seconds and only needs step 1. The tests train the model in a temporary folder and check its score, the answers of the service, the requests it has to refuse, many requests at once, and the download of the data.

## Results

The full analysis is in [notebook.ipynb](notebook.ipynb). In short:

### What the data shows

- **Only 15.5% of the sessions end in a purchase.** Always answering "no" would be right 84.5% of the time, so accuracy says little here.
- **Time on product pages** is, taken alone, the most informative feature the store has during the visit. The purchase rate goes from 2% with no time to 25% above 30 minutes.
- **November** has 24% of the sessions and 40% of the purchases, and **new visitors** buy more often than returning ones (25% against 14%).
- **`PageValues` is left out of the model.** It looks like the best feature by far, but the data suggests that it already includes the purchase itself. `BounceRates` and `ExitRates` are left out too, because they also seem to be calculated after the session ends. With the three of them the ROC AUC would be 0.93, but the store would not have these numbers during the visit.

### Models

Four models were tuned with 5-fold cross-validation on 80% of the sessions. The score is the average over the five parts, with the standard deviation between them.

| Model | Best parameters | ROC AUC |
| --- | --- | --- |
| Logistic regression | log transform and scaling, `alpha=1` | 0.738 ± 0.009 |
| Decision tree | `max_depth=6`, `min_samples_leaf=50` | 0.739 ± 0.013 |
| **Random forest (final)** | 200 trees, `max_depth=15`, `min_samples_leaf=5` | **0.766 ± 0.012** |
| XGBoost | 300 trees, `learning_rate=0.05`, `max_depth=4`, `min_child_weight=10` | 0.768 ± 0.010 |

The random forest and XGBoost tie: the gap between them is much smaller than the variation between the five parts. The random forest is the final model because the service then only needs scikit-learn, while XGBoost would add more than 260 MB of downloads to the Docker image.

### Final model on the test set

The test set is the other 20% of the sessions. No model was trained or tuned on it.

| Metric | Cross-validation | Test |
| --- | --- | --- |
| ROC AUC | 0.766 | 0.765 |
| Sessions flagged with a "yes" | 0.299 | 0.310 |
| Precision (flagged sessions that buy) | 0.315 | 0.302 |
| Recall (purchases that were flagged) | 0.608 | 0.605 |

In practice, with the 0.20 threshold the service says "yes" to 31% of the test sessions, and those contain 60% of the purchases. About 3 in 10 flagged sessions buy, twice the overall rate. That suits cheap actions, such as a banner or a chat offer, better than expensive discounts.

### Limitations

- The data describes finished sessions. Early in a visit there are fewer pages and seconds than in the sessions the model was trained on, so the first scores are less reliable.
- It covers one year of a single store, without January and April. November may not always be this strong, so the model should be retrained as new data comes in.
- The dataset doesn't document how the Google Analytics metrics were calculated. Leaving them out is a conclusion from the data, explained in section 4.5 of the notebook.
