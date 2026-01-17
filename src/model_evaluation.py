"""
Model Evaluation and Performance Analysis
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

class ModelEvaluator:
    def __init__(self, model_path, emotions=None):
        """
        Initialize evaluator
        
        Args:
            model_path: Path to trained model
            emotions: List of emotion labels
        """
        self.model = keras.models.load_model(model_path)
        self.emotions = emotions or ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate model on test set
        
        Args:
            X_test: Test images
            y_test: Test labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        print("Evaluating model on test set...")
        
        # Get predictions
        y_pred_probs = self.model.predict(X_test, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # Calculate accuracy
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        print(f"\nTest Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Classification report
        print("\n" + "="*60)
        print("Classification Report:")
        print("="*60)
        print(classification_report(y_test, y_pred, target_names=self.emotions))
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'y_pred': y_pred,
            'y_pred_probs': y_pred_probs,
            'y_true': y_test
        }
        
        return results
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """Plot and save confusion matrix"""
        if save_path is None:
            save_path = os.path.join('..', 'data', 'confusion_matrix.png')
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=self.emotions,
            yticklabels=self.emotions,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Confusion matrix saved as '{save_path}'")
        plt.close()
        
    def plot_per_class_accuracy(self, y_true, y_pred, save_path=None):
        """Plot accuracy per emotion class"""
        if save_path is None:
            save_path = os.path.join('..', 'data', 'class_accuracy.png')
        from sklearn.metrics import accuracy_score
        
        accuracies = []
        for i, emotion in enumerate(self.emotions):
            mask = y_true == i
            if mask.sum() > 0:
                class_acc = accuracy_score(y_true[mask], y_pred[mask])
                accuracies.append(class_acc * 100)
            else:
                accuracies.append(0)
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(self.emotions, accuracies, color='steelblue', edgecolor='black')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%',
                    ha='center', va='bottom', fontweight='bold')
        
        plt.title('Accuracy per Emotion Class', fontsize=16, fontweight='bold')
        plt.xlabel('Emotion', fontsize=12)
        plt.ylabel('Accuracy (%)', fontsize=12)
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Per-class accuracy plot saved as '{save_path}'")
        plt.close()
        
    def visualize_predictions(self, X_test, y_true, y_pred, y_pred_probs, 
                             num_samples=16, save_path=None):
        """Visualize sample predictions"""
        if save_path is None:
            save_path = os.path.join('..', 'data', 'predictions.png')
        indices = np.random.choice(len(X_test), num_samples, replace=False)
        
        fig, axes = plt.subplots(4, 4, figsize=(16, 16))
        axes = axes.ravel()
        
        for i, idx in enumerate(indices):
            img = X_test[idx].reshape(48, 48)
            true_label = self.emotions[y_true[idx]]
            pred_label = self.emotions[y_pred[idx]]
            confidence = y_pred_probs[idx][y_pred[idx]] * 100
            
            # Determine color based on correctness
            color = 'green' if y_true[idx] == y_pred[idx] else 'red'
            
            axes[i].imshow(img, cmap='gray')
            axes[i].set_title(
                f'True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)',
                color=color,
                fontweight='bold'
            )
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Prediction samples saved as '{save_path}'")
        plt.close()
        
    def analyze_misclassifications(self, X_test, y_true, y_pred, y_pred_probs):
        """Analyze most common misclassifications"""
        misclassified = y_true != y_pred
        
        if misclassified.sum() == 0:
            print("No misclassifications found!")
            return
        
        print(f"\nTotal misclassifications: {misclassified.sum()} / {len(y_true)} "
              f"({misclassified.sum()/len(y_true)*100:.2f}%)")
        
        # Find most confused pairs
        confusion_pairs = []
        for true_idx in range(len(self.emotions)):
            for pred_idx in range(len(self.emotions)):
                if true_idx != pred_idx:
                    count = ((y_true == true_idx) & (y_pred == pred_idx)).sum()
                    if count > 0:
                        confusion_pairs.append((
                            self.emotions[true_idx],
                            self.emotions[pred_idx],
                            count
                        ))
        
        # Sort by count
        confusion_pairs.sort(key=lambda x: x[2], reverse=True)
        
        print("\nTop 10 Most Common Misclassifications:")
        print("-" * 60)
        for i, (true_em, pred_em, count) in enumerate(confusion_pairs[:10], 1):
            print(f"{i}. {true_em} → {pred_em}: {count} times")

# Usage Example
if __name__ == "__main__":
    # Load test data
    X_test = np.load(os.path.join('..', 'data', 'X_test.npy'))
    y_test = np.load(os.path.join('..', 'data', 'y_test.npy'))
    
    # Initialize evaluator
    evaluator = ModelEvaluator(os.path.join('..', 'models', 'emotion_cnn_best.h5'))
    
    # Evaluate model
    results = evaluator.evaluate_model(X_test, y_test)
    
    # Generate visualizations
    evaluator.plot_confusion_matrix(results['y_true'], results['y_pred'])
    evaluator.plot_per_class_accuracy(results['y_true'], results['y_pred'])
    evaluator.visualize_predictions(
        X_test, 
        results['y_true'], 
        results['y_pred'],
        results['y_pred_probs']
    )
    
    # Analyze errors
    evaluator.analyze_misclassifications(
        X_test,
        results['y_true'],
        results['y_pred'],
        results['y_pred_probs']
    )
    
    print("\nEvaluation complete! Check the generated plots.")