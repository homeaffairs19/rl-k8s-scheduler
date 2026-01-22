# RL-Based Kubernetes Scheduler (Prototype)

An **experimental Reinforcement Learning (RL)–based Kubernetes scheduler** that uses a
**Transformer-based policy network** to make pod placement decisions based on cluster state.

This project is designed as a **research and learning prototype**, demonstrating how
machine learning techniques can be applied to Kubernetes scheduling decisions.

 **Important Notice**  
This project is **NOT production-ready**.  
It is intended strictly for **research, experimentation, and educational purposes**.

---

##  Key Features

- Reinforcement Learning–based scheduling policy
- Transformer architecture for modeling cluster state
- Online training with reward shaping
- Action masking based on node resource constraints
- Supports two execution modes:
  - **Simulation mode** (no Kubernetes required)
  - **Minikube-based real cluster testing**
- Direct pod binding using Kubernetes Python client
- Node-aware scheduling (CPU and memory)
- Model checkpointing and metric logging

---

##  Project Structure

```
rl-k8s-scheduler/
├── scheduler.py          # Main scheduler implementation
├── test-pod.yaml         # Example pod manifest for Minikube testing
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
└── .gitignore            # Git ignore rules
```

---

##  Requirements

### Software
- Python **3.9 or 3.10**
- pip
- (Optional) Minikube for real cluster testing

### Python Dependencies

Install all required dependencies using:

```
pip install -r requirements.txt
```

---

## Running the Scheduler

### Option 1: Simulation Mode (Recommended)

Simulation mode allows you to test the scheduler **without Kubernetes**.

```
python scheduler.py
```

In this mode:
- Nodes and pods are simulated
- Scheduling decisions are made by the RL model
- The policy is trained online
- No external cluster is required

---

### Option 2: Running with Minikube (Real Kubernetes)

 **Run only on Minikube or test clusters. Do NOT use on production clusters.**

#### Step 1: Start Minikube

```
minikube start
```

Verify cluster access:

```
kubectl get nodes
```

---

#### Step 2: Start the Scheduler

```
python scheduler.py
```

---

#### Step 3: Deploy a Test Pod

```
kubectl apply -f test-pod.yaml
```

Watch the pod status:

```
kubectl get pods -w
```

You should observe the pod transition from **Pending → Running**
after being scheduled by the custom scheduler logic.

---

##  How It Works

1. The scheduler monitors pending pods
2. Cluster state (nodes and available resources) is converted into a feature representation
3. A Transformer-based RL policy selects the most suitable node
4. The pod is bound to the selected node using the Kubernetes API
5. A reward signal is computed based on resource utilization and constraints
6. The policy is updated through online training

---

## Limitations

- Not registered as a native Kubernetes scheduler
- Uses direct pod binding (research-oriented approach)
- No leader election or high availability
- No admission controller integration
- Limited fault tolerance
- Not suitable for production environments

---

## Intended Use Cases

- Academic and research projects
- Learning Kubernetes scheduler internals
- Experimenting with ML-based systems optimization
- Reinforcement learning applied to distributed systems
- Portfolio or demonstration project

---

##  Future Improvements

- Native Kubernetes scheduler registration
- Offline training and dataset generation
- Multi-cluster support
- Improved reward shaping
- Production hardening and safety mechanisms
- Visualization dashboard for scheduling decisions

---



---

##  Acknowledgements

- Kubernetes Scheduler Architecture
- TensorFlow and Reinforcement Learning research
- Open-source Kubernetes community
