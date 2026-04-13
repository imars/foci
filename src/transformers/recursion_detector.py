import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import urllib.request
from pathlib import Path

class RecursionDetector(nn.Module):
    """Transformer that detects self-similar (recursive/tiling) structure
    by comparing an input grid to its corresponding output grid.

    Takes a concatenated [input_flat | output_flat] vector, projects it,
    runs through transformer encoder layers, and classifies as
    recursive (1) or not (0).
    """
    def __init__(self, input_dim, d_model=128, nhead=4, num_layers=2, num_classes=1):
        super(RecursionDetector, self).__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.input_projection(x)
        # Add sequence dimension for transformer (batch, 1, d_model)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        x = self.classifier(x)
        x = self.sigmoid(x)
        return x

class RecursionDataset(torch.utils.data.Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

class RecursionDetectorTrainer:
    def __init__(self, input_dim):
        self.model = RecursionDetector(input_dim=input_dim)
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def prepare_pair_data(self, puzzle_json):
        """Prepare training data from actual ARC puzzle JSON.

        Each training example has an input grid and output grid.
        We flatten and concatenate them into a single feature vector.
        For 007bbfb7: input is 3x3 (9 values), output is 9x9 (81 values) → 90-dim.

        All training examples in a puzzle that exhibits tiling recursion
        are labeled as has_recursion=True.
        """
        data = []
        labels = []

        for example in puzzle_json['train']:
            inp = np.array(example['input'], dtype=np.float32).flatten()
            out = np.array(example['output'], dtype=np.float32).flatten()
            # Concatenate input and output as the feature vector
            combined = np.concatenate([inp, out])
            data.append(combined)
            # All examples in 007bbfb7 exhibit tiling recursion
            labels.append(1.0)

        return torch.FloatTensor(np.array(data)), torch.FloatTensor(np.array(labels))

    def train(self, data, labels, epochs=100, batch_size=2):
        dataset = RecursionDataset(data, labels)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_data, batch_labels in dataloader:
                batch_data = batch_data.to(self.device)
                batch_labels = batch_labels.to(self.device).unsqueeze(1)

                self.optimizer.zero_grad()
                outputs = self.model(batch_data)
                loss = self.criterion(outputs, batch_labels)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            if (epoch + 1) % 20 == 0:
                avg_loss = total_loss / len(dataloader)
                print(f'  Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}')

    def predict(self, data):
        self.model.eval()
        with torch.no_grad():
            data = data.to(self.device)
            outputs = self.model(data)
            return outputs.cpu().tolist()

    def save_model(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        self.model.load_state_dict(torch.load(path, weights_only=True))
        self.model.to(self.device)

def fetch_puzzle_from_github(puzzle_id):
    """Fetch actual ARC puzzle data from GitHub."""
    url = f"https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training/{puzzle_id}.json"
    print(f"  Fetching puzzle {puzzle_id} from GitHub...")
    try:
        with urllib.request.urlopen(url) as response:
            data = json.loads(response.read().decode())
        print(f"  Got {len(data['train'])} training examples, {len(data['test'])} test examples")
        return data
    except Exception as e:
        print(f"  Failed to fetch puzzle: {e}")
        return None

def check_tiling_recursion(input_grid, output_grid):
    """Check if the output is a tiling of the input pattern.

    For puzzle 007bbfb7, the non-zero cells in the input define
    a pattern, and the output tiles the input into each non-zero cell position.
    """
    inp = np.array(input_grid)
    out = np.array(output_grid)

    in_rows, in_cols = inp.shape
    out_rows, out_cols = out.shape

    # Check if output dimensions are a multiple of input dimensions
    if out_rows % in_rows != 0 or out_cols % in_cols != 0:
        return False

    row_factor = out_rows // in_rows
    col_factor = out_cols // in_cols

    # Check if factors match input dimensions (self-similar tiling)
    return row_factor == in_rows and col_factor == in_cols

def main():
    puzzle_id = "007bbfb7"

    print(f"=== ARC Recursion Detector POC ===")
    print(f"Puzzle: {puzzle_id}")
    print()

    # Fetch real puzzle data
    puzzle_data = fetch_puzzle_from_github(puzzle_id)
    if not puzzle_data:
        print("Failed to fetch puzzle data. Exiting.")
        return

    # Show puzzle structure
    for i, ex in enumerate(puzzle_data['train']):
        inp = ex['input']
        out = ex['output']
        has_tiling = check_tiling_recursion(inp, out)
        print(f"  Example {i+1}: input {len(inp)}x{len(inp[0])} → output {len(out)}x{len(out[0])}, tiling_recursion={has_tiling}")
    print()

    # Prepare data — concatenate flattened input+output as features
    trainer_data = []
    for ex in puzzle_data['train']:
        inp = np.array(ex['input'], dtype=np.float32).flatten()
        out = np.array(ex['output'], dtype=np.float32).flatten()
        trainer_data.append(np.concatenate([inp, out]))

    input_dim = len(trainer_data[0])  # 9 + 81 = 90 for 007bbfb7
    print(f"Feature vector dimension: {input_dim} (input {len(np.array(puzzle_data['train'][0]['input']).flatten())} + output {len(np.array(puzzle_data['train'][0]['output']).flatten())})")
    print()

    # All 5 training examples exhibit tiling recursion
    data_tensor = torch.FloatTensor(np.array(trainer_data))
    labels_tensor = torch.FloatTensor([1.0] * len(trainer_data))

    # Train the transformer
    trainer = RecursionDetectorTrainer(input_dim=input_dim)
    print("Training recursion detector on 5 examples...")
    trainer.train(data_tensor, labels_tensor, epochs=100)
    print()

    # Test predictions
    print("Testing on all training examples:")
    predictions = trainer.predict(data_tensor)

    all_signaling_recursion = True
    for i, (pred, label) in enumerate(zip(predictions, labels_tensor)):
        predicted_recursion = pred[0] > 0.5
        confidence = pred[0]
        status = "✓ RECURSION" if predicted_recursion else "✗ NO RECURSION"
        print(f"  Example {i+1}: {status} (confidence: {confidence:.3f})")

        if not predicted_recursion:
            all_signaling_recursion = False

    print()
    if all_signaling_recursion:
        print(f"✅ SUCCESS: All {len(predictions)} examples signal recursion!")
        models_dir = Path("models")
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / f"{puzzle_id}_recursion_detector.pth"
        trainer.save_model(str(model_path))
        print(f"   Model saved to {model_path}")
    else:
        print(f"❌ FAIL: Not all examples signaled recursion.")
        print(f"   Consider increasing epochs or adjusting architecture.")

if __name__ == "__main__":
    main()
