import numpy as np
import random
import tensorflow as tf
from tensorflow.keras.layers import Dense, LayerNormalization, Dropout, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.layers import MultiHeadAttention, Input, Add
import collections
import matplotlib.pyplot as plt
import os
import time
import json
from datetime import datetime
import subprocess
import sys
import pandas as pd
import threading
import logging
import queue

# Configure logging with proper encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('k8s_scheduler.log', encoding='utf-8')  # Specify UTF-8 encoding
    ]
)
logger = logging.getLogger('k8s_scheduler')

# Kubernetes imports - wrapped in try/except to handle import errors
try:
    from kubernetes import client, config, watch
    KUBERNETES_AVAILABLE = True
except ImportError:
    logger.warning("Kubernetes Python client not installed. Running in simulation mode only.")
    KUBERNETES_AVAILABLE = False

# System Configuration
logger.info("==== System Configuration ====")
logger.info(f"TensorFlow version: {tf.__version__}")

# Check for hardware acceleration
gpus = tf.config.list_physical_devices('GPU')
logger.info(f"Available GPUs detected by TensorFlow: {len(gpus)}")

if gpus:
    try:
        # Configure TensorFlow to use memory growth
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logger.info(f"GPU setup successful: {len(gpus)} GPUs configured")
    except RuntimeError as e:
        logger.warning(f"GPU configuration error: {e}")
else:
    logger.warning("No GPU found. Running on CPU.")
    # Configure CPU for better performance
    logger.info("Optimizing for CPU operation...")
    # Allow TensorFlow to use more CPU cores
    tf.config.threading.set_inter_op_parallelism_threads(4)
    tf.config.threading.set_intra_op_parallelism_threads(4)

# Use mixed precision but with less aggressive policy for CPU
if gpus:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    logger.info("Mixed precision policy: mixed_float16")
else:
    # Use float32 for CPU to avoid numerical issues
    tf.keras.mixed_precision.set_global_policy('float32')
    logger.info("Mixed precision policy: float32 (CPU mode)")

# Enhanced K8s Helper Functions
class K8sClient:
    """Kubernetes client wrapper for cluster interaction with better error handling and Minikube support"""
    
    def __init__(self, in_cluster=False, use_minikube=True, simulation_mode=False):
        """
        Initialize Kubernetes client
        
        Args:
            in_cluster (bool): Whether running inside a kubernetes cluster
            use_minikube (bool): Try to use Minikube if available
            simulation_mode (bool): Run in simulation mode without a real cluster
        """
        self.simulation_mode = simulation_mode
        
        if simulation_mode or not KUBERNETES_AVAILABLE:
            logger.info("Running in simulation mode (no Kubernetes connection)")
            self.simulation_mode = True
            return
            
        try:
            if in_cluster:
                logger.info("Loading in-cluster configuration")
                config.load_incluster_config()
            elif use_minikube:
                # Try to find and use Minikube configuration
                self._setup_minikube_config()
            else:
                logger.info("Loading local kubeconfig")
                config.load_kube_config()
                
            # Initialize API clients
            self.core_v1 = client.CoreV1Api()
            self.apps_v1 = client.AppsV1Api()
            self.custom_api = client.CustomObjectsApi()
            self.scheduling_v1 = client.SchedulingV1Api()
            
            logger.info("Successfully connected to Kubernetes cluster")
            
            # Test connection
            self.cluster_info = self._get_cluster_info()
            logger.info(f"Connected to: {self.cluster_info['name']}")
            logger.info(f"Kubernetes version: {self.cluster_info['version']}")
            logger.info(f"Nodes: {len(self.cluster_info['nodes'])}")
            
        except Exception as e:
            logger.error(f"Failed to connect to Kubernetes: {str(e)}")
            logger.info("Falling back to simulation mode")
            self.simulation_mode = True
    
    def _setup_minikube_config(self):
        """Attempt to configure for Minikube"""
        logger.info("Attempting to set up Minikube configuration")
        
        try:
            # Check if Minikube is running
            result = subprocess.run(
                ["minikube", "status"], 
                capture_output=True, 
                text=True,
                check=False
            )
            
            if "Running" in result.stdout:
                logger.info("Minikube is running")
                
                # Try to get Minikube's kubeconfig
                home_dir = os.path.expanduser("~")
                kube_config_path = os.path.join(home_dir, ".kube", "config")
                
                # First try the standard location
                if os.path.exists(kube_config_path):
                    config.load_kube_config(kube_config_path)
                    logger.info(f"Loaded Kubernetes config from {kube_config_path}")
                else:
                    # Try to get config from Minikube command
                    cmd_result = subprocess.run(
                        ["minikube", "kubectl", "--", "config", "view", "--raw"],
                        capture_output=True,
                        text=True,
                        check=False
                    )
                    
                    if cmd_result.returncode == 0:
                        # Save the config to a temporary file
                        temp_config = os.path.join(os.getcwd(), "temp_kube_config")
                        with open(temp_config, "w") as f:
                            f.write(cmd_result.stdout)
                        
                        # Load the temporary config
                        config.load_kube_config(temp_config)
                        logger.info(f"Created and loaded temporary Minikube config")
                    else:
                        raise Exception("Failed to get Minikube kubectl config")
            else:
                # Try to start Minikube
                logger.info("Minikube not running, attempting to start it")
                subprocess.run(
                    ["minikube", "start"],
                    check=True
                )
                
                # Retry configuration
                self._setup_minikube_config()
                
        except FileNotFoundError:
            raise Exception("Minikube command not found. Please ensure Minikube is installed.")
        except Exception as e:
            raise Exception(f"Failed to configure Minikube: {str(e)}")
    
    def _get_cluster_info(self):
        """Get basic cluster information"""
        if self.simulation_mode:
            return {
                "name": "simulation-cluster",
                "version": "simulation",
                "nodes": ["simulation-node-1", "simulation-node-2"],
                "node_count": 2
            }
            
        try:
            nodes = self.core_v1.list_node().items
            version_info = self.core_v1.get_api_resources()
            
            # Try to get cluster name from context
            cluster_name = "kubernetes"
            try:
                contexts, active_context = config.list_kube_config_contexts()
                if active_context:
                    cluster_name = active_context.get('context', {}).get('cluster', 'kubernetes')
            except:
                pass
            
            return {
                "name": cluster_name,
                "version": version_info.group_version,
                "nodes": [node.metadata.name for node in nodes],
                "node_count": len(nodes)
            }
        except Exception as e:
            logger.error(f"Error getting cluster info: {str(e)}")
            return {
                "name": "unknown",
                "version": "unknown",
                "nodes": [],
                "node_count": 0
            }
    
    def get_nodes_status(self):
        """
        Get current status of all nodes
        
        Returns:
            List of dictionaries with node information
        """
        if self.simulation_mode:
            # Return simulated node data
            return self._get_simulated_nodes()
            
        try:
            nodes = self.core_v1.list_node().items
            result = []
            
            for node in nodes:
                # Extract capacity and allocatable resources
                capacity = node.status.capacity
                allocatable = node.status.allocatable
                
                # Check if node is schedulable
                schedulable = True
                for taint in node.spec.taints if node.spec.taints else []:
                    if taint.effect == 'NoSchedule':
                        schedulable = False
                        break
                        
                # Get pod list on this node
                field_selector = f'spec.nodeName={node.metadata.name},status.phase!=Failed,status.phase!=Succeeded'
                pods = self.core_v1.list_pod_for_all_namespaces(field_selector=field_selector).items
                
                # Calculate used resources
                cpu_used = 0
                memory_used = 0
                gpu_used = 0
                
                for pod in pods:
                    for container in pod.spec.containers:
                        resources = container.resources
                        if resources.requests:
                            if 'cpu' in resources.requests:
                                cpu_value = resources.requests['cpu']
                                # Convert CPU value to numeric (handle m suffix)
                                if cpu_value.endswith('m'):
                                    cpu_used += float(cpu_value[:-1]) / 1000
                                else:
                                    cpu_used += float(cpu_value)
                                    
                            if 'memory' in resources.requests:
                                mem_value = resources.requests['memory']
                                # Convert memory to numeric (handle Ki, Mi, Gi suffixes)
                                if mem_value.endswith('Ki'):
                                    memory_used += float(mem_value[:-2]) * 1024
                                elif mem_value.endswith('Mi'):
                                    memory_used += float(mem_value[:-2]) * 1024 * 1024
                                elif mem_value.endswith('Gi'):
                                    memory_used += float(mem_value[:-2]) * 1024 * 1024 * 1024
                                else:
                                    # Default to bytes
                                    memory_used += float(mem_value)
                        
                        # Check for GPUs
                        if resources.limits and 'nvidia.com/gpu' in resources.limits:
                            gpu_value = resources.limits['nvidia.com/gpu']
                            gpu_used += int(gpu_value)
                
                # Convert allocatable resources to numeric
                cpu_capacity = float(capacity['cpu'])
                memory_capacity = self._convert_k8s_memory(capacity['memory'])
                
                # Check for GPU availability
                gpu_capacity = 0
                if 'nvidia.com/gpu' in capacity:
                    gpu_capacity = int(capacity['nvidia.com/gpu'])
                
                # Calculate available resources
                result.append({
                    'name': node.metadata.name,
                    'schedulable': schedulable,
                    'cpu_capacity': cpu_capacity,
                    'cpu_used': cpu_used,
                    'cpu_available': cpu_capacity - cpu_used,
                    'memory_capacity': memory_capacity,
                    'memory_used': memory_used,
                    'memory_available': memory_capacity - memory_used,
                    'gpu_capacity': gpu_capacity,
                    'gpu_used': gpu_used,
                    'gpu_available': gpu_capacity - gpu_used,
                    'pods_running': len(pods),
                    'pod_capacity': int(capacity['pods']),
                    'labels': node.metadata.labels,
                    'conditions': {cond.type: cond.status for cond in node.status.conditions},
                    'taints': node.spec.taints if node.spec.taints else []
                })
                
            return result
        except Exception as e:
            logger.error(f"Error getting node status: {str(e)}")
            return self._get_simulated_nodes()
    
    def _get_simulated_nodes(self):
        """Generate simulated node data for testing"""
        return [
            {
                'name': 'minikube',
                'schedulable': True,
                'cpu_capacity': 4.0,
                'cpu_used': 1.5,
                'cpu_available': 2.5,
                'memory_capacity': 8 * 1024 * 1024 * 1024,  # 8Gi
                'memory_used': 2 * 1024 * 1024 * 1024,      # 2Gi
                'memory_available': 6 * 1024 * 1024 * 1024, # 6Gi
                'gpu_capacity': 0,
                'gpu_used': 0,
                'gpu_available': 0,
                'pods_running': 15,
                'pod_capacity': 110,
                'labels': {'kubernetes.io/hostname': 'minikube'},
                'conditions': {'Ready': 'True'},
                'taints': []
            },
            {
                'name': 'simulated-node-2',
                'schedulable': True,
                'cpu_capacity': 8.0,
                'cpu_used': 3.0,
                'cpu_available': 5.0,
                'memory_capacity': 16 * 1024 * 1024 * 1024, # 16Gi
                'memory_used': 8 * 1024 * 1024 * 1024,      # 8Gi
                'memory_available': 8 * 1024 * 1024 * 1024, # 8Gi
                'gpu_capacity': 0,
                'gpu_used': 0,
                'gpu_available': 0,
                'pods_running': 25,
                'pod_capacity': 110,
                'labels': {'kubernetes.io/hostname': 'simulated-node-2'},
                'conditions': {'Ready': 'True'},
                'taints': []
            }
        ]
    
    def _convert_k8s_memory(self, memory_string):
        """Convert kubernetes memory string to bytes"""
        if memory_string.endswith('Ki'):
            return float(memory_string[:-2]) * 1024
        elif memory_string.endswith('Mi'):
            return float(memory_string[:-2]) * 1024 * 1024
        elif memory_string.endswith('Gi'):
            return float(memory_string[:-2]) * 1024 * 1024 * 1024
        else:
            return float(memory_string)
    
    def get_pending_pods(self):
        """
        Get all pending pods that need scheduling
        
        Returns:
            List of dictionaries with pending pod information
        """
        if self.simulation_mode:
            # Return simulated pending pods
            return self._get_simulated_pending_pods()
            
        try:
            field_selector = 'status.phase=Pending'
            pending_pods = self.core_v1.list_pod_for_all_namespaces(field_selector=field_selector).items
            
            result = []
            for pod in pending_pods:
                # Skip pods that are already scheduled but still in pending phase
                if pod.spec.node_name:
                    continue
                    
                # Check if pod has scheduling issues
                scheduling_status = None
                if pod.status.conditions:
                    for condition in pod.status.conditions:
                        if condition.type == 'PodScheduled' and condition.status == 'False':
                            scheduling_status = condition.reason
                
                # Get resource requirements
                cpu_request = 0
                memory_request = 0
                gpu_request = 0
                
                for container in pod.spec.containers:
                    resources = container.resources
                    if resources.requests:
                        # CPU requests
                        if 'cpu' in resources.requests:
                            cpu_value = resources.requests['cpu']
                            if cpu_value.endswith('m'):
                                cpu_request += float(cpu_value[:-1]) / 1000
                            else:
                                cpu_request += float(cpu_value)
                        
                        # Memory requests
                        if 'memory' in resources.requests:
                            mem_value = resources.requests['memory']
                            memory_request += self._convert_k8s_memory(mem_value)
                    
                    # GPU requests
                    if resources.limits and 'nvidia.com/gpu' in resources.limits:
                        gpu_value = resources.limits['nvidia.com/gpu']
                        gpu_request += int(gpu_value)
                
                # Check for node affinity
                node_affinity = None
                if pod.spec.affinity and pod.spec.affinity.node_affinity:
                    node_affinity = pod.spec.affinity.node_affinity
                
                # Check for node selector
                node_selector = pod.spec.node_selector if pod.spec.node_selector else {}
                
                # Check for tolerations
                tolerations = pod.spec.tolerations if pod.spec.tolerations else []
                
                # Add to results
                result.append({
                    'name': pod.metadata.name,
                    'namespace': pod.metadata.namespace,
                    'uid': pod.metadata.uid,
                    'creation_time': pod.metadata.creation_timestamp,
                    'cpu_request': cpu_request,
                    'memory_request': memory_request,
                    'gpu_request': gpu_request,
                    'scheduling_status': scheduling_status,
                    'priority': pod.spec.priority if pod.spec.priority else 0,
                    'node_selector': node_selector,
                    'has_node_affinity': node_affinity is not None,
                    'tolerations': [t.key for t in tolerations],
                    'labels': pod.metadata.labels if pod.metadata.labels else {},
                    'owner_references': pod.metadata.owner_references if pod.metadata.owner_references else []
                })
            
            return result
        except Exception as e:
            logger.error(f"Error getting pending pods: {str(e)}")
            return self._get_simulated_pending_pods()
    
    def _get_simulated_pending_pods(self):
        """Generate simulated pending pods for testing"""
        # Generate 1-5 random pending pods
        num_pods = random.randint(1, 5)
        result = []
        
        for i in range(num_pods):
            pod_name = f"simulated-pod-{i}"
            result.append({
                'name': pod_name,
                'namespace': 'default',
                'uid': f"sim-uid-{pod_name}",
                'creation_time': datetime.now(),
                'cpu_request': random.uniform(0.1, 2.0),
                'memory_request': random.uniform(100 * 1024 * 1024, 1 * 1024 * 1024 * 1024),
                'gpu_request': 0,
                'scheduling_status': None,
                'priority': 0,
                'node_selector': {},
                'has_node_affinity': False,
                'tolerations': [],
                'labels': {'app': f"simulated-app-{i % 3}"},
                'owner_references': []
            })
        
        return result
    
    def schedule_pod(self, pod_name, namespace, node_name):
        """
        Schedule a pod to run on a specific node
    
        Args:
            pod_name (str): Name of the pod
            namespace (str): Namespace of the pod
            node_name (str): Name of the node to schedule on
        
        Returns:
            bool: True if successful, False otherwise
        """
        if self.simulation_mode:
            # Simulate scheduling success most of the time
            success = random.random() > 0.1  # 90% success rate
            if success:
                logger.info(f"Simulated scheduling pod {namespace}/{pod_name} on node {node_name}")
            else:
                logger.warning(f"Simulated scheduling failure for pod {namespace}/{pod_name} on node {node_name}")
            return success
        
        try:
            # Create a binding object
            target_ref = client.V1ObjectReference(
                api_version="v1",
                kind="Node",
                name=node_name
            )
        
            metadata = client.V1ObjectMeta(name=pod_name)
        
            binding = client.V1Binding(
                metadata=metadata,
                target=target_ref
            )
        
            logger.info(f"Creating binding for pod {namespace}/{pod_name} to node {node_name}")
        
            # Create the binding
            api_response = self.core_v1.create_namespaced_pod_binding(
    		name=pod_name,
    		namespace=namespace,
    body=binding
)

        
            logger.info(f"Final scheduling result for pod {pod_info['name']}: {'SUCCESS' if success else 'FAILED'}")

        
            # Check binding result
            return True
        
        except client.exceptions.ApiException as api_e:
            if api_e.status == 404:
                logger.error(f"Pod {namespace}/{pod_name} not found - may have been deleted")
            elif api_e.status == 409:
                logger.error(f"Conflict while scheduling pod {namespace}/{pod_name} - pod may already be scheduled")
            else:
                logger.error(f"API error scheduling pod {namespace}/{pod_name}: {api_e}")
            return False
        except Exception as e:
            logger.error(f"Failed to schedule pod {namespace}/{pod_name} on node {node_name}: {str(e)}")
            return False
    
    def watch_pending_pods(self, callback):
        """
        Watch for new pending pods and call the callback function
        
        Args:
            callback (function): Function to call when a new pending pod is detected
        """
        if self.simulation_mode:
            # Simulate pod events periodically in a separate thread
            def simulate_pod_events():
                while True:
                    # Create a simulated pod event every 10-30 seconds
                    sleep_time = random.uniform(10, 30)
                    time.sleep(sleep_time)
                    
                    # Generate a pod
                    pod_id = random.randint(1000, 9999)
                    pod_name = f"simulated-pod-{pod_id}"
                    
                    # Create a mock pod object
                    class MockPod:
                        pass
                        
                    class MockMetadata:
                        pass
                    
                    class MockSpec:
                        pass
                    
                    pod = MockPod()
                    pod.metadata = MockMetadata()
                    pod.spec = MockSpec()
                    
                    pod.metadata.name = pod_name
                    pod.metadata.namespace = "default"
                    pod.metadata.uid = f"sim-uid-{pod_name}"
                    pod.metadata.creation_timestamp = datetime.now()
                    
                    pod.spec.priority = 0
                    
                    logger.info(f"Simulated new pending pod event: {pod_name}")
                    callback(pod)
            
            # Start the simulation thread            
            thread = threading.Thread(target=simulate_pod_events)
            thread.daemon = True
            thread.start()
            return
            
        try:
            w = watch.Watch()
            for event in w.stream(self.core_v1.list_pod_for_all_namespaces, timeout_seconds=0):
                pod = event['object']
                if (pod.status.phase == 'Pending' and not pod.spec.node_name and 
                    event['type'] in ['ADDED', 'MODIFIED']):
                    callback(pod)
        except Exception as e:
            logger.error(f"Error watching for pending pods: {str(e)}")
            # Fall back to simulation mode for this functionality
            self.watch_pending_pods(callback)

    def evict_pod(self, pod_name, namespace):
        """
        Evict a pod from its current node
        
        Args:
            pod_name (str): Name of the pod
            namespace (str): Namespace of the pod
            
        Returns:
            bool: True if successful, False otherwise
        """
        if self.simulation_mode:
            # Simulate eviction success most of the time
            success = random.random() > 0.2  # 80% success rate
            if success:
                logger.info(f"Simulated successful eviction of pod {namespace}/{pod_name}")
            else:
                logger.info(f"Simulated eviction failure for pod {namespace}/{pod_name}")
            return success
        
        try:
            # Create an eviction object
            eviction = client.V1Eviction(
                metadata=client.V1ObjectMeta(
                    name=pod_name,
                    namespace=namespace
                )
            )
            
            # Evict the pod
            self.core_v1.create_namespaced_pod_eviction(
                name=pod_name,
                namespace=namespace,
                body=eviction
            )
            logger.info(f"Successfully evicted pod {namespace}/{pod_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to evict pod {namespace}/{pod_name}: {str(e)}")
            return False
    
    def get_metrics(self):
        """
        Get cluster metrics if metrics-server is installed
        
        Returns:
            dict: Metrics information or None if metrics-server is not installed
        """
        if self.simulation_mode:
            # Return simulated metrics
            return self._get_simulated_metrics()
            
        try:
            # Try to access metrics API
            node_metrics = self.custom_api.list_cluster_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                plural="nodes"
            )
            
            pod_metrics = self.custom_api.list_cluster_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                plural="pods"
            )
            
            return {
                'nodes': node_metrics,
                'pods': pod_metrics
            }
            
        except Exception as e:
            logger.warning(f"Unable to get metrics: {str(e)}")
            logger.warning("metrics-server may not be installed")
            return self._get_simulated_metrics()
    
    def _get_simulated_metrics(self):
        """Generate simulated metrics for testing"""
        # Simple simulated metrics
        return {
            'nodes': {
                'items': [
                    {
                        'metadata': {'name': 'minikube'},
                        'usage': {
                            'cpu': '1500m',
                            'memory': '2Gi'
                        }
                    },
                    {
                        'metadata': {'name': 'simulated-node-2'},
                        'usage': {
                            'cpu': '3000m',
                            'memory': '8Gi'
                        }
                    }
                ]
            },
            'pods': {
                'items': [
                    # Simulate metrics for 10 pods
                    *[{
                        'metadata': {
                            'name': f'simulated-pod-{i}',
                            'namespace': 'default'
                        },
                        'containers': [
                            {
                                'name': 'container-1',
                                'usage': {
                                    'cpu': f'{random.randint(50, 500)}m',
                                    'memory': f'{random.randint(50, 500)}Mi'
                                }
                            }
                        ]
                    } for i in range(10)]
                ]
            }
        }

class TransformerBlock(tf.keras.layers.Layer):
    """Transformer block for reinforcement learning policy"""
    
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim),
        ])
        
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)
    
    def call(self, inputs, training=False):
        """Forward pass through transformer block"""
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

class SchedulerPolicy(tf.keras.Model):
    """Reinforcement learning policy model using transformers"""
    
    def __init__(self, state_size, action_size, window_size=10,
                 embed_dim=64, num_heads=4, ff_dim=128, num_transformer_blocks=3):
        super(SchedulerPolicy, self).__init__()
        
        self.state_size = state_size
        self.action_size = action_size
        self.window_size = window_size
        
        # Input embedding layer
        self.embedding = Dense(embed_dim, activation="relu")
        
        # Positional encoding
        self.position_embedding = tf.keras.layers.Embedding(
            input_dim=window_size, output_dim=embed_dim
        )
        
        # Transformer blocks
        self.transformer_blocks = [
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(num_transformer_blocks)
        ]
        
        # Policy head (action probabilities)
        self.policy_head = Dense(action_size, activation="softmax")
        
        # Value head (state value)
        self.value_head = Dense(1)
    
    def call(self, inputs, training=False):
        """Forward pass through the policy network"""
        # Input shape: [batch_size, window_size, state_size]
        
        # Create position array for the window size
        positions = tf.range(start=0, limit=tf.shape(inputs)[1], delta=1)
        positions = tf.expand_dims(positions, axis=0)  # [1, window_size]
        positions = tf.tile(positions, [tf.shape(inputs)[0], 1])  # [batch_size, window_size]
        
        # Get position embeddings
        pos_embedding = self.position_embedding(positions)  # [batch_size, window_size, embed_dim]
        
        # Get input embeddings
        x = self.embedding(inputs)  # [batch_size, window_size, embed_dim]
        
        # Add position embeddings
        x = x + pos_embedding
        
        # Apply transformer blocks
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x, training=training)
        
        # Get sequence representation (use the last token)
        x = x[:, -1, :]
        
        # Get policy and value outputs
        policy = self.policy_head(x)
        value = self.value_head(x)
        
        return policy, value

class K8sScheduler:
    """Kubernetes scheduler using reinforcement learning for decision making"""
    
    def __init__(self, k8s_client=None, simulation_mode=False, 
                 learning_rate=0.001, discount_factor=0.99,
                 model_path=None, training_enabled=True):
        """
        Initialize K8s scheduler with RL policy
        
        Args:
            k8s_client (K8sClient): Kubernetes client instance
            simulation_mode (bool): Whether to run in simulation mode
            learning_rate (float): Learning rate for policy updates
            discount_factor (float): Discount factor for future rewards
            model_path (str): Path to saved model weights
            training_enabled (bool): Whether to train the model or just use it
        """
        # Initialize kubernetes client
        self.k8s_client = k8s_client if k8s_client else K8sClient(simulation_mode=simulation_mode)
        self.simulation_mode = simulation_mode or self.k8s_client.simulation_mode
        
        # Model parameters
        self.window_size = 10  # How many past observations to keep in state
        self.state_size = 14   # Number of features in the state vector (changed from 15 to 14)
        self.action_size = 0   # Will be determined by number of nodes
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.training_enabled = training_enabled
        
        # Experience storage
        self.memory = []
        self.max_memory_size = 10000
        self.batch_size = 32
        
        # Runtime tracking
        self.current_state = None
        self.history = collections.deque(maxlen=self.window_size)
        self.scheduled_pods = {}  # Track scheduled pods and their nodes
        self.last_action = None
        self.last_state = None
        
        # Metrics
        self.metrics = {
            'pending_pods': [],  # Total pending pods over time
            'scheduling_success': [],  # Success rate
            'scheduling_time': [],  # Time to schedule pods
            'node_utilization': []  # Node utilization over time
        }
        
        # Training stats
        self.episode = 0
        self.steps = 0
        self.total_reward = 0
        
        # Initialize policy model and nodes
        self._init_nodes()
        self._init_policy()
        
        # Load model if path provided
        if model_path and os.path.exists(model_path):
            try:
                self.policy_model.load_weights(model_path)
                logger.info(f"Successfully loaded model from {model_path}")
            except Exception as e:
                logger.error(f"Failed to load model: {str(e)}")
        
        # Set up optimizer if training is enabled
        if training_enabled:
            self.optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    def _init_nodes(self):
        """Initialize node information and action space"""
        # Get node information
        self.nodes = self.k8s_client.get_nodes_status()
        
        # Set action space size to number of nodes
        self.action_size = len(self.nodes)
        if self.action_size == 0:
            logger.warning("No nodes found! Using fallback action size of 2")
            self.action_size = 2  # Fallback for simulation
        
        logger.info(f"Initialized scheduler with {self.action_size} nodes")
    
    def _init_policy(self):
        """Initialize the policy neural network"""
        # Create policy model
        self.policy_model = SchedulerPolicy(
            state_size=self.state_size,
            action_size=self.action_size,
            window_size=self.window_size,
            embed_dim=64,
            num_heads=4,
            ff_dim=128,
            num_transformer_blocks=3
        )
        
        # Compile the model if training is enabled
        if self.training_enabled:
            self.policy_model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
                loss=[
                    tf.keras.losses.CategoricalCrossentropy(),  # Policy loss
                    tf.keras.losses.MeanSquaredError()         # Value loss
                ]
            )
        
        # Dummy forward pass to build the model
        dummy_input = np.zeros((1, self.window_size, self.state_size))
        self.policy_model(dummy_input)
        
        # Print model summary
        self.policy_model.summary()
    
    def update_nodes(self):
        """Update node information"""
        # Get latest node status
        self.nodes = self.k8s_client.get_nodes_status()
        
        # Update action space if number of nodes changed
        if len(self.nodes) != self.action_size and len(self.nodes) > 0:
            logger.info(f"Node count changed from {self.action_size} to {len(self.nodes)}")
            self.action_size = len(self.nodes)
            
            # Need to reinitialize the policy due to action space change
            self._init_policy()
    
    def preprocess_pod(self, pod):
        """
        Extract features from a pod object
        
        Args:
            pod: Pod object (from k8s API or simulated)
            
        Returns:
            dict: Extracted pod features
        """
        if isinstance(pod, dict):
            # Already preprocessed or simulated pod
            return pod
            
        try:
            # Extract basic information
            pod_info = {
                'name': pod.metadata.name if hasattr(pod.metadata, 'name') else 'unknown',
                'namespace': pod.metadata.namespace if hasattr(pod.metadata, 'namespace') else 'default',
                'uid': pod.metadata.uid if hasattr(pod.metadata, 'uid') else 'unknown',
                'creation_time': pod.metadata.creation_timestamp if hasattr(pod.metadata, 'creation_timestamp') else datetime.now(),
                'priority': pod.spec.priority if hasattr(pod.spec, 'priority') and pod.spec.priority else 0,
                'labels': pod.metadata.labels if hasattr(pod.metadata, 'labels') else {},
                'owner_references': pod.metadata.owner_references if hasattr(pod.metadata, 'owner_references') else []
            }
            
            # Extract resource requirements
            cpu_request = 0
            memory_request = 0
            gpu_request = 0
            
            if hasattr(pod, 'spec') and hasattr(pod.spec, 'containers'):
                for container in pod.spec.containers:
                    if hasattr(container, 'resources'):
                        resources = container.resources
                        if hasattr(resources, 'requests') and resources.requests:
                            # CPU requests
                            if 'cpu' in resources.requests:
                                cpu_value = resources.requests['cpu']
                                if isinstance(cpu_value, str) and cpu_value.endswith('m'):
                                    cpu_request += float(cpu_value[:-1]) / 1000
                                else:
                                    cpu_request += float(cpu_value)
                            
                            # Memory requests
                            if 'memory' in resources.requests:
                                mem_value = resources.requests['memory']
                                if isinstance(mem_value, str):
                                    if mem_value.endswith('Ki'):
                                        memory_request += float(mem_value[:-2]) * 1024
                                    elif mem_value.endswith('Mi'):
                                        memory_request += float(mem_value[:-2]) * 1024 * 1024
                                    elif mem_value.endswith('Gi'):
                                        memory_request += float(mem_value[:-2]) * 1024 * 1024 * 1024
                                    else:
                                        memory_request += float(mem_value)
                                else:
                                    memory_request += float(mem_value)
                        
                        # GPU requests
                        if hasattr(resources, 'limits') and resources.limits and 'nvidia.com/gpu' in resources.limits:
                            gpu_value = resources.limits['nvidia.com/gpu']
                            gpu_request += int(gpu_value)
            
            # Add resource requirements to pod info
            pod_info['cpu_request'] = cpu_request if cpu_request > 0 else 0.1
            pod_info['memory_request'] = memory_request if memory_request > 0 else 128 * 1024 * 1024  # Default to 128Mi
            pod_info['gpu_request'] = gpu_request
            
            # Check for node selector and affinity
            pod_info['node_selector'] = pod.spec.node_selector if hasattr(pod.spec, 'node_selector') and pod.spec.node_selector else {}
            pod_info['has_node_affinity'] = False
            if hasattr(pod.spec, 'affinity') and pod.spec.affinity and hasattr(pod.spec.affinity, 'node_affinity'):
                pod_info['has_node_affinity'] = True
            
            # Check for tolerations
            pod_info['tolerations'] = []
            if hasattr(pod.spec, 'tolerations') and pod.spec.tolerations:
                pod_info['tolerations'] = [t.key for t in pod.spec.tolerations]
            
            return pod_info
            
        except Exception as e:
            logger.error(f"Error preprocessing pod: {str(e)}")
            # Return a minimal pod info dictionary
            return {
                'name': getattr(pod, 'name', getattr(pod.metadata, 'name', 'unknown')) if hasattr(pod, 'metadata') else 'unknown',
                'namespace': 'default',
                'cpu_request': 0.1,
                'memory_request': 128 * 1024 * 1024,  # 128Mi
                'gpu_request': 0,
                'priority': 0
            }
    
    def build_state(self, pod, nodes):
        """
        Build state representation for policy input
        
        Args:
            pod (dict): Preprocessed pod information
            nodes (list): List of node status dictionaries
            
        Returns:
            np.array: State vector for policy input
        """
        # Pod features
        pod_features = [
            pod['cpu_request'],                       # CPU request
            pod['memory_request'] / (1024 * 1024 * 1024),  # Memory request in GB
            pod['gpu_request'],                       # GPU request
            pod['priority'] / 100 if 'priority' in pod else 0,  # Priority (normalized)
            1.0 if pod.get('has_node_affinity', False) else 0.0,  # Has node affinity
            len(pod.get('node_selector', {})) > 0     # Has node selector
        ]
        
        # Global cluster features
        total_cpu_capacity = sum(node['cpu_capacity'] for node in nodes) if nodes else 1.0
        total_cpu_used = sum(node['cpu_used'] for node in nodes) if nodes else 0.0
        total_memory_capacity = sum(node['memory_capacity'] for node in nodes) if nodes else 1.0
        total_memory_used = sum(node['memory_used'] for node in nodes) if nodes else 0.0
        total_gpu_capacity = sum(node['gpu_capacity'] for node in nodes) if nodes else 1.0
        total_gpu_used = sum(node['gpu_used'] for node in nodes) if nodes else 0.0
        
        global_features = [
            total_cpu_used / total_cpu_capacity if total_cpu_capacity > 0 else 0,  # CPU utilization
            total_memory_used / total_memory_capacity if total_memory_capacity > 0 else 0,  # Memory utilization
            total_gpu_used / total_gpu_capacity if total_gpu_capacity > 0 else 0,  # GPU utilization
            len(nodes)  # Number of nodes
        ]
        
        # Clock features for time awareness (cyclical encoding)
        now = datetime.now()
        hour_sin = np.sin(2 * np.pi * now.hour / 24)
        hour_cos = np.cos(2 * np.pi * now.hour / 24)
        day_sin = np.sin(2 * np.pi * now.weekday() / 7)
        day_cos = np.cos(2 * np.pi * now.weekday() / 7)
        
        time_features = [hour_sin, hour_cos, day_sin, day_cos]
        
        # Combine all features (removed one feature to match 14 instead of 15)
        state = np.array(pod_features + global_features + time_features)
        
        return state
    
    def build_state_window(self, current_state):
        """
        Build a window of states for the transformer input
        
        Args:
            current_state (np.array): Current state vector
            
        Returns:
            np.array: Window of states
        """
        # Add current state to history
        self.history.append(current_state)
        
        # If history isn't long enough, pad with zeros
        while len(self.history) < self.window_size:
            self.history.appendleft(np.zeros_like(current_state))
        
        # Convert history to numpy array
        state_window = np.array(self.history)
        
        # Reshape for model input [batch_size=1, window_size, state_size]
        state_window = np.expand_dims(state_window, axis=0)
        
        return state_window
    
    def select_action(self, state_window, pod):
        """
        Select an action (node) for a pod using the policy
        
        Args:
            state_window (np.array): Window of states
            pod (dict): Preprocessed pod information
            
        Returns:
            int: Index of selected node
            float: Value prediction
        """
        # Get action probabilities and value from policy
        action_probs, value = self.policy_model(state_window)
        
        # Convert to numpy for easier manipulation
        action_probs = action_probs.numpy()[0]
        value = value.numpy()[0][0]
        
        # Filter invalid actions (nodes that can't fit the pod)
        valid_actions = []
        
        for i, node in enumerate(self.nodes):
            if i >= len(action_probs):
                # Safety check if action space doesn't match nodes
                continue
                
            # Check if node can accommodate pod
            can_schedule = (
                node['cpu_available'] >= pod['cpu_request'] and
                node['memory_available'] >= pod['memory_request'] and
                node['gpu_available'] >= pod['gpu_request']
            )
            
            # Check node selector requirements
            node_selector_match = True
            for key, value in pod.get('node_selector', {}).items():
                if key not in node['labels'] or node['labels'][key] != value:
                    node_selector_match = False
                    break
            
            # Check if node is schedulable
            if can_schedule and node_selector_match and node['schedulable']:
                valid_actions.append(i)
        
        # If no valid actions, return random node (fallback)
        if not valid_actions:
            logger.warning(f"No valid nodes for pod {pod['name']}!")
            return random.randint(0, len(self.nodes)-1) if self.nodes else 0, value
        
        # Extract probabilities of valid actions
        valid_probs = action_probs[valid_actions]
        
        # Normalize probabilities to sum to 1
        if np.sum(valid_probs) > 0:
            valid_probs = np.clip(valid_probs,1e-6,1.0)
            valid_probs = valid_probs / np.sum(valid_probs)
        else:
            valid_probs = np.ones_like(valid_probs) / len(valid_probs)
        
        # Select action based on probabilities
        action_idx = np.random.choice(len(valid_actions), p=valid_probs)
        action = valid_actions[action_idx]
        
        return action, value
    
    def calculate_reward(self, pod, node_idx, success):
        """
        Calculate reward for taking an action
    
        Args:
            pod (dict): Pod information
            node_idx (int): Selected node index
            success (bool): Whether scheduling was successful
        
        Returns:
            float: Reward value
        """
        if not success:
            # Negative reward for scheduling failure
            logger.warning(f"Scheduling failed for pod {pod['name']} - reward: -10.0")
            return -10.0
        
        # Safety check - make sure we have nodes
        if not self.nodes or node_idx >= len(self.nodes):
            logger.warning(f"Invalid node index {node_idx}, nodes length: {len(self.nodes)}")
            return -5.0
            
        # Base reward for successful scheduling
        reward = 1.0
        reward_breakdown = {"base": 1.0}
    
        # Get node information
        node = self.nodes[node_idx]
    
        # Calculate resource efficiency reward component
        # Better reward if node is already partially utilized
        cpu_before = node['cpu_used'] / node['cpu_capacity'] if node['cpu_capacity'] > 0 else 0
        mem_before = node['memory_used'] / node['memory_capacity'] if node['memory_capacity'] > 0 else 0
    
        # Calculate utilization after scheduling
        cpu_after = (node['cpu_used'] + pod['cpu_request']) / node['cpu_capacity'] if node['cpu_capacity'] > 0 else 0
        mem_after = (node['memory_used'] + pod['memory_request']) / node['memory_capacity'] if node['memory_capacity'] > 0 else 0
    
        # Target utilization (prefer nodes 70-80% utilized)
        target_util = 0.75
    
        # Better reward if moving toward target utilization
        cpu_score = 1.0 - abs(cpu_after - target_util) / target_util
        mem_score = 1.0 - abs(mem_after - target_util) / target_util
    
        # Add resource efficiency component
        efficiency_reward = (cpu_score + mem_score) / 2.0
        reward += 3.0 * efficiency_reward
        reward_breakdown["efficiency"] = 3.0 * efficiency_reward
    
        # Penalty for unbalanced cpu/memory allocation
        balance_penalty = abs(cpu_after - mem_after)
        reward -= balance_penalty
        reward_breakdown["balance_penalty"] = -balance_penalty
    
        # Add bonus for high-priority pods
        if 'priority' in pod and pod['priority'] > 0:
            priority_bonus = pod['priority'] / 100.0  # Normalize
            reward += priority_bonus
            reward_breakdown["priority_bonus"] = priority_bonus
    
        # Add bonus for handling GPU workloads properly
        if pod['gpu_request'] > 0 and node['gpu_capacity'] > 0:
            gpu_bonus = 2.0
            reward += gpu_bonus
            reward_breakdown["gpu_bonus"] = gpu_bonus
    
        # Log detailed reward breakdown
        logger.info(f"Reward breakdown for pod {pod['name']} on node {node['name']}:")
        logger.info(f"  CPU before: {cpu_before:.2f}, after: {cpu_after:.2f}")
        logger.info(f"  Memory before: {mem_before:.2f}, after: {mem_after:.2f}")
        for component, value in reward_breakdown.items():
            logger.info(f"  {component}: {value:.2f}")
        logger.info(f"  Total reward: {reward:.2f}")
    
        return reward
    
    def store_experience(self, state, action, reward, next_state, done):
        """
        Store experience for training
        
        Args:
            state: Current state window
            action: Action taken
            reward: Reward received
            next_state: Next state window
            done: Whether episode is done
        """
        if not self.training_enabled:
            return
            
        # Add experience to memory
        self.memory.append((state, action, reward, next_state, done))
        
        # Limit memory size
        if len(self.memory) > self.max_memory_size:
            self.memory.pop(0)
    
    @tf.function
    def _train_step(self, states, actions, rewards, dones, next_values):
        """
        Perform single training step using actor-critic algorithm
        
        Args:
            states: Batch of state windows
            actions: Batch of actions taken
            rewards: Batch of rewards received
            dones: Batch of done flags
            next_values: Batch of next state values
            
        Returns:
            tuple: (policy_loss, value_loss, entropy)
        """
        # Calculate advantages and returns
        dones = tf.cast(dones,tf.float32)
        rewards = tf.cast(rewards,tf.float32)
        next_values = tf.cast(next_values,tf.float32)
        returns = rewards + (1.0 - dones) * self.discount_factor * next_values
        
        
        with tf.GradientTape() as tape:
            # Forward pass
            logits, values = self.policy_model(states)
            
            # Convert values to 1D
            values = tf.squeeze(values)
            
            # Calculate advantage
            advantages = returns - values
            
            # Convert actions to one-hot
            actions_one_hot = tf.one_hot(actions, self.action_size)
            
            # Policy loss
            neg_log_prob = tf.nn.softmax_cross_entropy_with_logits(
                logits=logits, labels=actions_one_hot
            )
            policy_loss = tf.reduce_mean(neg_log_prob * tf.stop_gradient(advantages))
            
            # Value loss
            value_loss = tf.reduce_mean(tf.square(returns - values))
            
            # Entropy for exploration
            entropy = tf.reduce_mean(
                tf.nn.softmax_cross_entropy_with_logits(
                    logits=logits, labels=tf.nn.softmax(logits)
                )
            )
            
            # Total loss (negative entropy promotes exploration)
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
        
        # Calculate gradients and update weights
        gradients = tape.gradient(loss, self.policy_model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.policy_model.trainable_variables))
        
        return policy_loss, value_loss, entropy
    
    def train(self):
        """Train the policy model using stored experiences"""
        if not self.training_enabled or len(self.memory) < self.batch_size:
            return None
            
        # Sample a batch of experiences
        indices = np.random.choice(len(self.memory), self.batch_size, replace=False)
        batch = [self.memory[i] for i in indices]
        
        # Unpack batch
        states = np.vstack([experience[0] for experience in batch])
        actions = np.array([experience[1] for experience in batch])
        rewards = np.array([experience[2] for experience in batch])
        next_states = np.vstack([experience[3] for experience in batch])
        dones = np.array([experience[4] for experience in batch])
        
        # Get next state values
        _, next_values = self.policy_model(next_states)
        next_values = next_values.numpy().flatten()
        
        # Train model
        policy_loss, value_loss, entropy = self._train_step(
            states, actions, rewards, dones, next_values
        )
        
        return {
            'policy_loss': float(policy_loss.numpy()),
            'value_loss': float(value_loss.numpy()),
            'entropy': float(entropy.numpy())
        }
    
    def schedule_pod(self, pod):
        """
        Schedule a pod to a node using the RL policy
    
        Args:
            pod: Pod object from k8s API or dict
        
        Returns:
            bool: Whether scheduling was successful
        """
        # Update node information
        self.update_nodes()
    
        # Preprocess pod if needed
        pod_info = self.preprocess_pod(pod)
    
        logger.info(f"Attempting to schedule pod: {pod_info['name']} in namespace {pod_info.get('namespace', 'default')}")
        logger.info(f"Pod resources: CPU={pod_info['cpu_request']}, Memory={pod_info['memory_request']/(1024*1024):.2f}MB, GPU={pod_info['gpu_request']}")
    
        # Check if we have any schedulable nodes
        schedulable_nodes = [n for n in self.nodes if n['schedulable']]
        if not schedulable_nodes:
            logger.error("No schedulable nodes available in the cluster")
            return False
    
        # Build state
        current_state = self.build_state(pod_info, self.nodes)
        state_window = self.build_state_window(current_state)
    
        # Select action (node)
        node_idx, value = self.select_action(state_window, pod_info)
    
        # Safety check for node index
        if node_idx >= len(self.nodes):
            logger.error(f"Selected node index {node_idx} out of range! Using fallback.")
            # Find first node with enough resources
            for i, node in enumerate(self.nodes):
                if (node['cpu_available'] >= pod_info['cpu_request'] and
                    node['memory_available'] >= pod_info['memory_request'] and
                    node['gpu_available'] >= pod_info['gpu_request'] and
                    node['schedulable']):
                    node_idx = i
                    break
            else:
                # If no suitable node found, use the first schedulable node
                for i, node in enumerate(self.nodes):
                    if node['schedulable']:
                        node_idx = i
                        break
                else:
                    logger.error("No schedulable nodes found for fallback!")
                    return False
    
        # Get node name
        node_name = self.nodes[node_idx]['name']
    
        # Log detailed node selection info
        logger.info(f"Selected node {node_name} for pod {pod_info['name']}")
        logger.info(f"Node {node_name} resources before scheduling:")
        logger.info(f"  CPU: {self.nodes[node_idx]['cpu_used']:.2f}/{self.nodes[node_idx]['cpu_capacity']:.2f}")
        logger.info(f"  Memory: {self.nodes[node_idx]['memory_used']/(1024*1024*1024):.2f}GB/{self.nodes[node_idx]['memory_capacity']/(1024*1024*1024):.2f}GB")
        logger.info(f"  GPU: {self.nodes[node_idx]['gpu_used']}/{self.nodes[node_idx]['gpu_capacity']}")
    
        # Try to schedule pod on selected node
        start_time = time.time()
    
        # Add debug info for scheduling
        logger.info(f"Calling Kubernetes API to schedule pod {pod_info['name']} to node {node_name}")
    
        try:
            success = self.k8s_client.schedule_pod(
                pod_info['name'], pod_info.get('namespace', 'default'), node_name
            )
        
            # Update node resources optimistically if scheduling succeeded
            if success:
                self.nodes[node_idx]['cpu_used'] += pod_info['cpu_request']
                self.nodes[node_idx]['memory_used'] += pod_info['memory_request']
                if pod_info['gpu_request'] > 0:
                    self.nodes[node_idx]['gpu_used'] += pod_info['gpu_request']
                
            scheduling_time = time.time() - start_time
            logger.info(f"Scheduling completed in {scheduling_time:.4f} seconds, success: {success}")
        except Exception as e:
            logger.error(f"Exception during scheduling: {str(e)}")
            success = False
            scheduling_time = time.time() - start_time
    
        # Calculate reward
        reward = self.calculate_reward(pod_info, node_idx, success)
    
        # Update total reward
        self.total_reward += reward
    
        # Store experience (done=True for every pod as each scheduling is independent)
        if self.last_state is not None and self.training_enabled:
            self.store_experience(
                self.last_state, self.last_action, reward, state_window, True
            )
    
        # Update last state and action
        self.last_state = state_window
        self.last_action = node_idx
    
        # Increment steps
        self.steps += 1
    
        # Store result for metrics
        if success:
            self.scheduled_pods[pod_info.get('uid', pod_info['name'])] = node_name
    
        # Update metrics
        pending_pods = self.k8s_client.get_pending_pods()
        self.metrics['pending_pods'].append(len(pending_pods))
        self.metrics['scheduling_success'].append(1.0 if success else 0.0)
        self.metrics['scheduling_time'].append(scheduling_time)
    
        # Node utilization metrics
        utilization = {}
        for node in self.nodes:
            utilization[node['name']] = {
                'cpu': node['cpu_used'] / node['cpu_capacity'] if node['cpu_capacity'] > 0 else 0,
                'memory': node['memory_used'] / node['memory_capacity'] if node['memory_capacity'] > 0 else 0,
                'gpu': node['gpu_used'] / node['gpu_capacity'] if node['gpu_capacity'] > 0 else 0
            }
        self.metrics['node_utilization'].append(utilization)
    
        # Train model
        if self.steps % 10 == 0 and self.training_enabled:
            training_metrics = self.train()
            if training_metrics:
                logger.info(f"Training metrics: {training_metrics}")
    
        # Save model periodically
        if self.steps % 100 == 0 and self.training_enabled:
            self._save_model()
            self._save_metrics()
    
        logger.info(f"Final scheduling result for pod {pod_info['name']}: {'SUCCESS' if success else 'FAILED'}")
        logger.info(f"Total reward: {reward:.2f}, Cumulative reward: {self.total_reward:.2f}")
    
        return success
    
    def run_scheduler_loop(self):
        """Run the main scheduler loop processing pending pods"""
        logger.info("Starting scheduler loop")
   
        # Queue for pending pods
        pod_queue = queue.Queue()
    
        # Callback for new pending pods
        def pod_callback(pod):
            """Add new pending pod to queue"""
            try:
                pod_queue.put(pod)
                if hasattr(pod, 'metadata') and hasattr(pod.metadata, 'name') and hasattr(pod.metadata, 'namespace'):
                    logger.info(f"New pending pod detected: {pod.metadata.name} in namespace {pod.metadata.namespace}")
                else:
                    logger.info(f"New pending pod detected: {pod}")
            except Exception as e:
                logger.error(f"Error in pod callback: {str(e)}")
    
        # Register callback for new pods
        if not self.simulation_mode:
            self.k8s_client.watch_pending_pods(callback=pod_callback)
        
        # Main loop
        while True:
            try:
                # Check if there are pods in the queue
                try:
                    # Wait for a pod with timeout
                    pod = pod_queue.get(timeout=5)
                    
                    # Schedule the pod
                    success = self.schedule_pod(pod)
                    
                    # Log result
                    if hasattr(pod, 'metadata') and hasattr(pod.metadata, 'name'):
                        logger.info(f"Scheduled pod {pod.metadata.name}: {'SUCCESS' if success else 'FAILED'}")
                    else:
                        logger.info(f"Scheduled pod: {'SUCCESS' if success else 'FAILED'}")
                        
                except queue.Empty:
                    # No pods in queue, check for pending pods directly
                    pending_pods = self.k8s_client.get_pending_pods()
                    
                    if pending_pods:
                        logger.info(f"Found {len(pending_pods)} pending pods")
                        for pod in pending_pods:
                            pod_queue.put(pod)
                    else:
                        # No pending pods, update nodes and wait
                        self.update_nodes()
                        time.sleep(1)
                
                # Update node information periodically
                self.update_nodes()
                
                # If in simulation mode, check if we should exit
                if self.simulation_mode and pod_queue.empty() and not self.k8s_client.get_pending_pods():
                    logger.info("No more pods to schedule in simulation mode, exiting loop")
                    break
                    
            except KeyboardInterrupt:
                logger.info("Scheduler interrupted, exiting loop")
                break
            except Exception as e:
                logger.error(f"Error in scheduler loop: {str(e)}")
                time.sleep(1)
    
    def _save_model(self):
        """Save the policy model"""
        if not self.training_enabled:
            return
            
        try:
            # Create directory if it doesn't exist
            os.makedirs('models', exist_ok=True)
            
            # Save model with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_path = f"models/scheduler_model_{timestamp}.h5"
            
            self.policy_model.save_weights(model_path)
            logger.info(f"Model saved to {model_path}")
            
            # Also save as latest model
            latest_path = "models/scheduler_model_latest.h5"
            self.policy_model.save_weights(latest_path)
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
    
    def _save_metrics(self):
        """Save metrics to file"""
        try:
            # Create directory if it doesn't exist
            os.makedirs('metrics', exist_ok=True)
            
            # Save metrics with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            metrics_path = f"metrics/scheduler_metrics_{timestamp}.json"
            
            # Convert metrics to JSON-serializable format
            serializable_metrics = {
                'pending_pods': self.metrics['pending_pods'],
                'scheduling_success': self.metrics['scheduling_success'],
                'scheduling_time': self.metrics['scheduling_time'],
                'node_utilization': [
                    {node: {k: float(v) for k, v in util.items()} 
                     for node, util in util_dict.items()}
                    for util_dict in self.metrics['node_utilization']
                ],
                'total_reward': float(self.total_reward),
                'steps': self.steps,
                'episode': self.episode
            }
            
            with open(metrics_path, 'w') as f:
                json.dump(serializable_metrics, f, indent=2)
                
            logger.info(f"Metrics saved to {metrics_path}")
        except Exception as e:
            logger.error(f"Error saving metrics: {str(e)}")
    
    def get_metrics_summary(self):
        """Get a summary of current metrics
        
        Returns:
            dict: Summary metrics
        """
        # Calculate success rate
        if self.metrics['scheduling_success']:
            success_rate = sum(self.metrics['scheduling_success']) / len(self.metrics['scheduling_success'])
        else:
            success_rate = 0.0
            
        # Calculate average scheduling time
        if self.metrics['scheduling_time']:
            avg_scheduling_time = sum(self.metrics['scheduling_time']) / len(self.metrics['scheduling_time'])
        else:
            avg_scheduling_time = 0.0
            
        # Calculate average node utilization
        avg_node_utilization = {}
        if self.metrics['node_utilization']:
            latest_utilization = self.metrics['node_utilization'][-1]
            for node, util in latest_utilization.items():
                avg_node_utilization[node] = {
                    'cpu': float(util['cpu']),
                    'memory': float(util['memory']),
                    'gpu': float(util['gpu'])
                }
        
        # Return summary
        return {
            'success_rate': success_rate,
            'avg_scheduling_time': avg_scheduling_time,
            'current_pending_pods': self.metrics['pending_pods'][-1] if self.metrics['pending_pods'] else 0,
            'total_pods_scheduled': len(self.scheduled_pods),
            'node_utilization': avg_node_utilization,
            'total_reward': float(self.total_reward),
            'steps': self.steps
        }
    
    def shutdown(self):
        """Gracefully shutdown the scheduler"""
        logger.info("Shutting down scheduler")
        
        # Save model and metrics
        if self.training_enabled:
            self._save_model()
            self._save_metrics()
            
        # Close K8s client
        if hasattr(self.k8s_client, 'close'):
            self.k8s_client.close()
            
        logger.info("Scheduler shutdown complete")


class SchedulerPolicy(tf.keras.Model):
    """
    Neural network policy model for the K8s scheduler
    using a transformer architecture
    """
    
    def __init__(self, state_size, action_size, window_size, 
                 embed_dim=64, num_heads=4, ff_dim=128, num_transformer_blocks=3):
        """
        Initialize policy model
        
        Args:
            state_size (int): Size of each state vector
            action_size (int): Number of possible actions (nodes)
            window_size (int): Size of state window
            embed_dim (int): Embedding dimension
            num_heads (int): Number of attention heads
            ff_dim (int): Feed-forward dimension
            num_transformer_blocks (int): Number of transformer blocks
        """
        super(SchedulerPolicy, self).__init__()
        
        # Store parameters
        self.state_size = state_size
        self.action_size = action_size
        self.window_size = window_size
        
        # Input embedding
        self.embedding = tf.keras.layers.Dense(embed_dim, activation='relu')
        
        # Positional encoding
        self.pos_encoding = self._positional_encoding(window_size, embed_dim)
        
        # Transformer blocks
        self.transformer_blocks = []
        for _ in range(num_transformer_blocks):
            self.transformer_blocks.append(
                self._transformer_block(embed_dim, num_heads, ff_dim)
            )
        
        # Global attention pooling
        self.global_pooling = tf.keras.layers.GlobalAveragePooling1D()
        
        # Output heads
        self.policy_head = tf.keras.layers.Dense(action_size)
        self.value_head = tf.keras.layers.Dense(1)
    
    def _positional_encoding(self, max_length, d_model):
        """
        Create positional encoding for transformer
        
        Args:
            max_length (int): Maximum sequence length
            d_model (int): Model dimension
            
        Returns:
            tf.Tensor: Positional encoding
        """
        positions = np.arange(max_length)[:, np.newaxis]
        depths = np.arange(d_model)[np.newaxis, :] // 2 * 2
        
        angle_rates = 1 / np.power(10000, depths / d_model)
        angle_rads = positions * angle_rates
        
        # Apply sin to even indices and cos to odd indices
        pos_encoding = np.zeros_like(angle_rads)
        pos_encoding[:, 0::2] = np.sin(angle_rads[:, 0::2])
        pos_encoding[:, 1::2] = np.cos(angle_rads[:, 1::2])
        
        return tf.cast(pos_encoding, dtype=tf.float32)
    
    def _transformer_block(self, embed_dim, num_heads, ff_dim):
        """
        Create a transformer block
        
        Args:
            embed_dim (int): Embedding dimension
            num_heads (int): Number of attention heads
            ff_dim (int): Feed-forward dimension
            
        Returns:
            list: Layers in the transformer block
        """
        return [
            # Multi-head attention
            tf.keras.layers.MultiHeadAttention(
                num_heads=num_heads, key_dim=embed_dim//num_heads
            ),
            # Layer normalization
            tf.keras.layers.LayerNormalization(epsilon=1e-6),
            # Feed-forward network
            tf.keras.Sequential([
                tf.keras.layers.Dense(ff_dim, activation='relu'),
                tf.keras.layers.Dense(embed_dim)
            ]),
            # Layer normalization
            tf.keras.layers.LayerNormalization(epsilon=1e-6)
        ]
    
    def call(self, inputs):
        """
        Forward pass through the model
        
        Args:
            inputs (tf.Tensor): Input tensor of shape [batch_size, window_size, state_size]
            
        Returns:
            tuple: (policy_logits, value)
        """
        # Input shape: [batch_size, window_size, state_size]
        x = self.embedding(inputs)  # [batch_size, window_size, embed_dim]
        
        # Add positional encoding
        x = x + self.pos_encoding
        
        # Apply transformer blocks
        for i, block in enumerate(self.transformer_blocks):
            # Multi-head attention
            attention_output = block[0](x, x)
            
            # Add & norm
            x = block[1](x + attention_output)
            
            # Feed-forward
            ff_output = block[2](x)
            
            # Add & norm
            x = block[3](x + ff_output)
        
        # Global pooling
        x = self.global_pooling(x)  # [batch_size, embed_dim]
        
        # Policy and value heads
        policy_logits = self.policy_head(x)  # [batch_size, action_size]
        value = self.value_head(x)  # [batch_size, 1]
        
        return policy_logits, value


class K8sClient:
    """
    Client to interact with Kubernetes API
    """
    
    def __init__(self, simulation_mode=False):
        """
        Initialize Kubernetes client
        
        Args:
            simulation_mode (bool): Whether to run in simulation mode
        """
        self.simulation_mode = simulation_mode
        
        # Initialize real client if not in simulation mode
        if not simulation_mode:
            try:
                from kubernetes import client, config, watch
                
                # Load configuration
                try:
                    config.load_incluster_config()
                    logger.info("Using in-cluster configuration")
                except:
                    config.load_kube_config()
                    logger.info("Using kubeconfig file")
                
                # Create API clients
                self.core_api = client.CoreV1Api()
                self.watch = watch.Watch()
                
                logger.info("Kubernetes client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Kubernetes client: {str(e)}")
                self.simulation_mode = True
                logger.warning("Falling back to simulation mode")
        
        # Initialize simulation data if in simulation mode
        if self.simulation_mode:
            self._init_simulation()
    
    def _init_simulation(self):
        """Initialize simulation data"""
        logger.info("Initializing simulation environment")
        
        # Create simulated nodes
        self.sim_nodes = [
            {
                'name': f'node-{i}',
                'cpu_capacity': 8.0,
                'memory_capacity': 32 * 1024 * 1024 * 1024,  # 32 GB
                'gpu_capacity': 2 if i % 3 == 0 else 0,  # Every 3rd node has GPUs
                'cpu_used': 0.5,  # Some base utilization
                'memory_used': 2 * 1024 * 1024 * 1024,  # 2 GB base utilization
                'gpu_used': 0,
                'schedulable': True,
                'labels': {
                    'kubernetes.io/hostname': f'node-{i}',
                    'role': 'worker',
                    'gpu': 'true' if i % 3 == 0 else 'false'
                }
            }
            for i in range(5)  # 5 simulated nodes
        ]
        for node in self.sim_nodes:
    	    node['cpu_available'] = node['cpu_capacity'] - node['cpu_used']
    	    node['memory_available'] = node['memory_capacity'] - node['memory_used']
    	    node['gpu_available'] = node['gpu_capacity'] - node['gpu_used']

        
        # Create simulated pending pods
        self.sim_pending_pods = collections.deque([
            {
                'name': f'pod-{i}',
                'namespace': 'default',
                'uid': f'pod-{i}-uid',
                'creation_time': datetime.now(),
                'priority': 0,
                'cpu_request': random.uniform(0.1, 1.0),
                'memory_request': random.randint(100, 1000) * 1024 * 1024,  # 100-1000 MB
                'gpu_request': 1 if i % 10 == 0 else 0,  # Every 10th pod needs GPU
                'node_selector': {'gpu': 'true'} if i % 10 == 0 else {},
                'labels': {}
            }
            for i in range(50)  # 50 simulated pods
        ])
        
        # Scheduled pods
        self.sim_scheduled_pods = {}
        
        logger.info(f"Simulation initialized with {len(self.sim_nodes)} nodes and {len(self.sim_pending_pods)} pending pods")
    
    def get_nodes_status(self):
        """
        Get status of all nodes
        
        Returns:
            list: List of node status dictionaries
        """
        if self.simulation_mode:
            return self.sim_nodes
        
        try:
            nodes = []
            
            # Get nodes from API
            node_list = self.core_api.list_node()
            
            for node in node_list.items:
                # Extract node status
                status = {
                    'name': node.metadata.name,
                    'schedulable': not node.spec.unschedulable if hasattr(node.spec, 'unschedulable') else True,
                    'labels': node.metadata.labels or {},
                    'cpu_capacity': 0.0,
                    'memory_capacity': 0,
                    'gpu_capacity': 0,
                    'cpu_used': 0.0,
                    'memory_used': 0,
                    'gpu_used': 0
                }
                
                # Extract capacity
                if hasattr(node.status, 'capacity'):
                    if 'cpu' in node.status.capacity:
                        cpu_str = node.status.capacity['cpu']
                        status['cpu_capacity'] = float(cpu_str)
                    
                    if 'memory' in node.status.capacity:
                        mem_str = node.status.capacity['memory']
                        # Convert Ki, Mi, Gi to bytes
                        if mem_str.endswith('Ki'):
                            status['memory_capacity'] = int(mem_str[:-2]) * 1024
                        elif mem_str.endswith('Mi'):
                            status['memory_capacity'] = int(mem_str[:-2]) * 1024 * 1024
                        elif mem_str.endswith('Gi'):
                            status['memory_capacity'] = int(mem_str[:-2]) * 1024 * 1024 * 1024
                        else:
                            status['memory_capacity'] = int(mem_str)
                    
                    # GPU capacity
                    if 'nvidia.com/gpu' in node.status.capacity:
                        status['gpu_capacity'] = int(node.status.capacity['nvidia.com/gpu'])
                
                # Get pods running on this node to calculate usage
                field_selector = f"spec.nodeName={node.metadata.name},status.phase=Running"
                pods = self.core_api.list_pod_for_all_namespaces(field_selector=field_selector)
                
                # Calculate resource usage
                for pod in pods.items:
                    for container in pod.spec.containers:
                        if hasattr(container, 'resources') and hasattr(container.resources, 'requests'):
                            resources = container.resources.requests or {}
                            
                            # CPU usage
                            if 'cpu' in resources:
                                cpu_str = resources['cpu']
                                if cpu_str.endswith('m'):
                                    status['cpu_used'] += float(cpu_str[:-1]) / 1000
                                else:
                                    status['cpu_used'] += float(cpu_str)
                            
                            # Memory usage
                            if 'memory' in resources:
                                mem_str = resources['memory']
                                if mem_str.endswith('Ki'):
                                    status['memory_used'] += int(mem_str[:-2]) * 1024
                                elif mem_str.endswith('Mi'):
                                    status['memory_used'] += int(mem_str[:-2]) * 1024 * 1024
                                elif mem_str.endswith('Gi'):
                                    status['memory_used'] += int(mem_str[:-2]) * 1024 * 1024 * 1024
                                else:
                                    status['memory_used'] += int(mem_str)
                            
                            # GPU usage
                            if 'nvidia.com/gpu' in resources:
                                status['gpu_used'] += int(resources['nvidia.com/gpu'])
                
                # Calculate available resources
                status['cpu_available'] = status['cpu_capacity'] - status['cpu_used']
                status['memory_available'] = status['memory_capacity'] - status['memory_used']
                status['gpu_available'] = status['gpu_capacity'] - status['gpu_used']
                
                nodes.append(status)
            
            return nodes
        except Exception as e:
            logger.error(f"Error getting node status: {str(e)}")
            return []
    
    def get_pending_pods(self):
        """
        Get list of pending pods
        
        Returns:
            list: List of pending pods
        """
        if self.simulation_mode:
            return list(self.sim_pending_pods)
        
        try:
            # Get pods with status "Pending"
            field_selector = "status.phase=Pending"
            pods = self.core_api.list_pod_for_all_namespaces(field_selector=field_selector)
            
            # Filter pods that haven't been scheduled yet
            pending_pods = []
            for pod in pods.items:
                if not pod.spec.node_name:  # Pod hasn't been assigned to a node
                    pending_pods.append(pod)
            
            return pending_pods
        except Exception as e:
            logger.error(f"Error getting pending pods: {str(e)}")
            return []
    
    def schedule_pod(self, pod_name, namespace, node_name):
        """
        Schedule a pod to a node
        
        Args:
            pod_name (str): Name of the pod
            namespace (str): Namespace of the pod
            node_name (str): Name of the node to schedule to
            
        Returns:
            bool: Whether scheduling was successful
        """
        if self.simulation_mode:
            # Simulate scheduling
            for i, pod in enumerate(self.sim_pending_pods):
                if pod['name'] == pod_name:
                    # Remove from pending
                    self.sim_pending_pods.remove(pod)
                    
                    # Add to scheduled
                    self.sim_scheduled_pods[pod['uid']] = {
                        'pod': pod,
                        'node': node_name
                    }
                    
                    logger.info(f"[SIM] Scheduled pod {pod_name} to node {node_name}")
                    return True
            
            logger.warning(f"[SIM] Pod {pod_name} not found for scheduling")
            return False
        
        try:
            # Find the pod
            pod = self.core_api.read_namespaced_pod(name=pod_name, namespace=namespace)
            
            # Create binding
            binding = client.V1Binding(
                metadata=client.V1ObjectMeta(name=pod_name),
                target=client.V1ObjectReference(
                    api_version="v1",
                    kind="Node",
                    name=node_name
                )
            )
            
            # Submit binding
            self.core_api.create_namespaced_binding(namespace=namespace, body=binding)
            
            logger.info(f"Successfully bound pod {pod_name} to node {node_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to bind pod {pod_name} to node {node_name}: {str(e)}")
            return False
    
    def watch_pending_pods(self, callback):
        """
        Watch for new pending pods
        
        Args:
            callback: Function to call when a new pending pod is detected
        """
        if self.simulation_mode:
            # In simulation mode, just return what we have
            for pod in self.sim_pending_pods:
                callback(pod)
            return
        
        try:
            # Start watching in a separate thread
            def watch_pods():
                field_selector = "status.phase=Pending"
                
                while True:
                    try:
                        # Stream events for pending pods
                        for event in self.watch.stream(
                            self.core_api.list_pod_for_all_namespaces,
                            field_selector=field_selector,
                            timeout_seconds=60
                        ):
                            pod = event['object']
                            
                            # Check if pod hasn't been scheduled yet
                            if not pod.spec.node_name:
                                callback(pod)
                    except Exception as e:
                        logger.error(f"Error in pod watch stream: {str(e)}")
                        time.sleep(5)  # Wait before retry
            
            # Start watching thread
            watch_thread = threading.Thread(target=watch_pods, daemon=True)
            watch_thread.start()
            
            logger.info("Started watching for pending pods")
        except Exception as e:
            logger.error(f"Failed to start pod watch: {str(e)}")
    
    def close(self):
        """Close any connections"""
        if not self.simulation_mode and hasattr(self, 'watch'):
            self.watch.stop()
            logger.info("Closed Kubernetes watch")


# Set up logging
def setup_logging():
    """Set up logging configuration"""
    # Create logger
    logger = logging.getLogger('k8s_scheduler')
    logger.setLevel(logging.INFO)
    
    # Create console handler
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(console)
    
    return logger


# Global logger
logger = setup_logging()


if __name__ == "__main__":
    # Parse command line arguments
    import argparse
    
    parser = argparse.ArgumentParser(description='Kubernetes scheduler with RL')
    parser.add_argument('--simulation', action='store_true', help='Run in simulation mode')
    parser.add_argument('--model', type=str, help='Path to model weights', default=None)
    parser.add_argument('--no-training', action='store_true', help='Disable training')
    args = parser.parse_args()
    
    # Create scheduler
    scheduler = K8sScheduler(
        simulation_mode=args.simulation,
        model_path=args.model,
        training_enabled=not args.no_training
    )
    
    try:
        # Run scheduler loop
        scheduler.run_scheduler_loop()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        # Shutdown scheduler
        scheduler.shutdown()
