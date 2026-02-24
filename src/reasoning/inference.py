"""
Context-aware inference module for claim verification with retrieved evidence.
Uses fine-tuned Qwen2-VL model with RAG context.
"""

import os
import json
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

# Lazy imports for heavy dependencies
torch = None
tqdm = None

def _ensure_dependencies():
    """Lazy load heavy dependencies."""
    global torch, tqdm
    if torch is None:
        import torch as _torch
        torch = _torch
    if tqdm is None:
        from tqdm import tqdm as _tqdm
        tqdm = _tqdm


@dataclass

class RetrievedContext:
    """Structured retrieved context for a claim."""
    claim: str
    sources: List[Dict[str, Any]]
    top_k: int = 3
    
    def format_context(self) -> str:
        """Format retrieved sources as context string."""
        if not self.sources:
            return "No external evidence available."
        
        context_parts = []
        for i, source in enumerate(self.sources[:self.top_k], 1):
            source_type = source.get('source_type', 'unknown')
            title = source.get('title', 'Untitled')
            text = source.get('text', source.get('snippet', ''))[:500]  # Limit text length
            score = source.get('final_score', 0)
            url = source.get('url', '')
            
            context_parts.append(
                f"[Source {i}] ({source_type}, relevance: {score:.2f})\n"
                f"Title: {title}\n"
                f"Content: {text}\n"
                f"URL: {url}"
            )
        
        return "\n\n".join(context_parts)


class ContextAwareInference:
    """
    Inference module that incorporates retrieved context for claim verification.
    """
    
    def __init__(
        self,
        base_model_path: str = "Qwen/Qwen2-VL-7B-Instruct",
        lora_adapter_path: Optional[str] = None,
        device: str = "auto",
        use_context: bool = True,
        top_k_sources: int = 3,
        max_context_length: int = 1500
    ):
        """
        Initialize the inference module.
        
        Args:
            base_model_path: Path to the base Qwen2-VL model
            lora_adapter_path: Path to LoRA adapter (fine-tuned weights)
            device: Device to run inference on
            use_context: Whether to include retrieved context in prompts
            top_k_sources: Number of top sources to include in context
            max_context_length: Maximum length of context text
        """
        self.base_model_path = base_model_path
        self.lora_adapter_path = lora_adapter_path
        self.device = device
        self.use_context = use_context
        self.top_k_sources = top_k_sources
        self.max_context_length = max_context_length
        
        self.model = None
        self.processor = None
        self._loaded = False
    
    def load_model(self):
        """Load the model and processor."""
        if self._loaded:
            return
        
        _ensure_dependencies()
        
        from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
        from peft import PeftModel
        
        print(f"Loading base model from {self.base_model_path}...")
        
        self.processor = Qwen2VLProcessor.from_pretrained(
            self.base_model_path,
            min_pixels=256 * 256,
            max_pixels=1280 * 1280
        )
        
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.base_model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map=self.device
        )
        
        if self.lora_adapter_path and os.path.exists(self.lora_adapter_path):
            print(f"Loading LoRA adapter from {self.lora_adapter_path}...")
            self.model = PeftModel.from_pretrained(self.model, self.lora_adapter_path)
        
        self.model.eval()
        self._loaded = True
        print("Model loaded successfully!")
    
    def build_prompt_with_context(
        self,
        claim: str,
        context: Optional[RetrievedContext] = None,
        image_path: Optional[str] = None
    ) -> List[Dict]:
        """
        Build the prompt messages with retrieved context.
        
        Args:
            claim: The claim to verify
            context: Retrieved context object
            image_path: Optional path to claim image
            
        Returns:
            List of message dictionaries for the model
        """
        content = []
        
        # Add image if provided
        if image_path and os.path.exists(image_path):
            content.append({
                "type": "image",
                "image": image_path
            })
        
        # Build text prompt with context
        if self.use_context and context and context.sources:
            formatted_context = context.format_context()
            # Truncate if too long
            if len(formatted_context) > self.max_context_length:
                formatted_context = formatted_context[:self.max_context_length] + "..."
            
            prompt_text = (
                f"You are a fact-checking assistant. Use the following retrieved evidence to help verify the claim.\n\n"
                f"=== Retrieved Evidence ===\n"
                f"{formatted_context}\n\n"
                f"=== Claim to Verify ===\n"
                f"Claim: {claim}\n\n"
                f"Based on the evidence above and the image (if provided), determine the truthfulness of this claim and explain briefly."
            )
        else:
            prompt_text = (
                f"Claim: {claim}\n"
                f"Determine the truthfulness and explain briefly."
            )
        
        content.append({
            "type": "text",
            "text": prompt_text
        })
        
        messages = [{
            "role": "user",
            "content": content
        }]
        
        return messages
    
    def infer_single(
        self,
        claim: str,
        context: Optional[RetrievedContext] = None,
        image_path: Optional[str] = None,
        max_new_tokens: int = 512
    ) -> str:
        """
        Run inference on a single claim.
        
        Args:
            claim: The claim to verify
            context: Retrieved context object
            image_path: Optional path to claim image
            max_new_tokens: Maximum tokens to generate
            
        Returns:
            Generated response text
        """
        if not self._loaded:
            self.load_model()
        
        _ensure_dependencies()
        
        from qwen_vl_utils import process_vision_info
        
        messages = self.build_prompt_with_context(claim, context, image_path)
        
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        
        device = next(self.model.parameters()).device
        inputs = inputs.to(device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.2
            )
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        
        return output_text


class RAGInferencePipeline:
    """
    Complete RAG pipeline combining retrieval results with model inference.
    """
    
    def __init__(
        self,
        inference_module: ContextAwareInference,
        retrieval_results_path: str,
        test_data_path: Optional[str] = None,
        output_path: str = "inference_results.json"
    ):
        """
        Initialize the RAG inference pipeline.
        
        Args:
            inference_module: The context-aware inference module
            retrieval_results_path: Path to retrieval results JSONL file
            test_data_path: Optional path to original test data JSON
            output_path: Path to save inference results
        """
        self.inference = inference_module
        self.retrieval_results_path = retrieval_results_path
        self.test_data_path = test_data_path
        self.output_path = output_path
        
        self.retrieval_data = {}
        self.test_data = []
    
    def load_retrieval_results(self):
        """Load retrieval results into memory."""
        print(f"Loading retrieval results from {self.retrieval_results_path}...")
        
        with open(self.retrieval_results_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                # Index by claim for matching
                claim = item.get('claim', '')
                self.retrieval_data[claim] = item
        
        print(f"Loaded {len(self.retrieval_data)} retrieval results")
    
    def load_test_data(self):
        """Load test data if provided."""
        if not self.test_data_path:
            return
        
        print(f"Loading test data from {self.test_data_path}...")
        
        with open(self.test_data_path, 'r', encoding='utf-8') as f:
            self.test_data = json.load(f)
        
        print(f"Loaded {len(self.test_data)} test samples")
    
    def extract_claim_from_test_item(self, item: Dict) -> str:
        """Extract claim text from test data item."""
        try:
            content = item['messages'][0]['content']
            for c in content:
                if c['type'] == 'text':
                    text = c['text']
                    # Extract claim from "Claim: XXX\n" format
                    if 'Claim:' in text:
                        claim_part = text.split('Claim:')[1].split('\n')[0].strip()
                        return claim_part
            return ""
        except (KeyError, IndexError):
            return ""
    
    def extract_image_from_test_item(self, item: Dict, base_dir: str) -> Optional[str]:
        """Extract image path from test data item."""
        try:
            content = item['messages'][0]['content']
            for c in content:
                if c['type'] == 'image':
                    image_path = c['image']
                    # Handle relative paths
                    if image_path.startswith('../'):
                        image_path = os.path.join(base_dir, image_path)
                    elif image_path.startswith('./'):
                        image_path = os.path.join(base_dir, image_path[2:])
                    return image_path
            return None
        except (KeyError, IndexError):
            return None
    
    def get_context_for_claim(self, claim: str) -> Optional[RetrievedContext]:
        """Get retrieved context for a claim."""
        # Find matching retrieval result
        retrieval_item = self.retrieval_data.get(claim)
        
        if not retrieval_item:
            # Try fuzzy matching
            for stored_claim, item in self.retrieval_data.items():
                if claim.lower() in stored_claim.lower() or stored_claim.lower() in claim.lower():
                    retrieval_item = item
                    break
        
        if not retrieval_item:
            return None
        
        sources = retrieval_item.get('reranked_documents', [])
        
        return RetrievedContext(
            claim=claim,
            sources=sources,
            top_k=self.inference.top_k_sources
        )
    
    def run_inference_on_retrieval_results(self) -> List[Dict]:
        """
        Run inference on all retrieval results.
        
        Returns:
            List of inference results
        """
        _ensure_dependencies()
        self.load_retrieval_results()
        
        results = []
        
        print(f"\nRunning inference on {len(self.retrieval_data)} claims...")
        
        for claim, retrieval_item in tqdm(self.retrieval_data.items()):
            try:
                context = RetrievedContext(
                    claim=claim,
                    sources=retrieval_item.get('reranked_documents', []),
                    top_k=self.inference.top_k_sources
                )
                
                # Run inference
                response = self.inference.infer_single(
                    claim=claim,
                    context=context,
                    image_path=None  # No image for retrieval-only inference
                )
                
                result = {
                    'id': retrieval_item.get('id', ''),
                    'claim': claim,
                    'context_used': context.format_context()[:500] + '...' if context.sources else 'None',
                    'num_sources': len(context.sources),
                    'prediction': response,
                    'status': 'success'
                }
                
            except Exception as e:
                result = {
                    'id': retrieval_item.get('id', ''),
                    'claim': claim,
                    'prediction': '',
                    'status': 'error',
                    'error': str(e)
                }
            
            results.append(result)
        
        return results
    
    def run_inference_with_images(self, base_dir: str) -> List[Dict]:
        """
        Run inference with both retrieval context and images from test data.
        
        Args:
            base_dir: Base directory for resolving image paths
            
        Returns:
            List of inference results
        """
        _ensure_dependencies()
        self.load_retrieval_results()
        self.load_test_data()
        
        if not self.test_data:
            print("No test data loaded, falling back to retrieval-only inference")
            return self.run_inference_on_retrieval_results()
        
        results = []
        
        print(f"\nRunning inference on {len(self.test_data)} test samples with images...")
        
        for item in tqdm(self.test_data):
            try:
                claim = self.extract_claim_from_test_item(item)
                image_path = self.extract_image_from_test_item(item, base_dir)
                
                # Get ground truth
                ground_truth = ""
                try:
                    ground_truth = item['messages'][1]['content'][0]['text']
                except (KeyError, IndexError):
                    pass
                
                # Get retrieval context
                context = self.get_context_for_claim(claim)
                
                # Determine if context is actually used in prompt
                actually_used_context = (
                    self.inference.use_context
                    and context is not None
                    and len(context.sources) > 0
                )
                
                # Run inference
                response = self.inference.infer_single(
                    claim=claim,
                    context=context,
                    image_path=image_path
                )
                
                result = {
                    'claim': claim,
                    'image_path': image_path,
                    'has_context': actually_used_context,
                    'num_sources': len(context.sources) if actually_used_context else 0,
                    'ground_truth': ground_truth,
                    'prediction': response,
                    'status': 'success'
                }
                
            except Exception as e:
                result = {
                    'claim': claim if 'claim' in dir() else '',
                    'prediction': '',
                    'status': 'error',
                    'error': str(e)
                }
            
            results.append(result)
        
        return results
    
    def save_results(self, results: List[Dict]):
        """Save inference results to file."""
        os.makedirs(os.path.dirname(self.output_path) or '.', exist_ok=True)
        
        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to {self.output_path}")
        
        # Print summary
        success_count = sum(1 for r in results if r.get('status') == 'success')
        print(f"Total: {len(results)}, Success: {success_count}, Errors: {len(results) - success_count}")


def create_inference_pipeline(
    retrieval_results_path: str,
    base_model_path: str = "Qwen/Qwen2-VL-7B-Instruct",
    lora_adapter_path: Optional[str] = None,
    test_data_path: Optional[str] = None,
    output_path: str = "inference_results.json",
    use_context: bool = True,
    top_k_sources: int = 3
) -> RAGInferencePipeline:
    """
    Factory function to create a RAG inference pipeline.
    
    Args:
        retrieval_results_path: Path to retrieval results JSONL
        base_model_path: Base model path
        lora_adapter_path: Optional LoRA adapter path
        test_data_path: Optional test data path
        output_path: Output path for results
        use_context: Whether to use retrieval context
        top_k_sources: Number of sources to include
        
    Returns:
        Configured RAGInferencePipeline
    """
    inference_module = ContextAwareInference(
        base_model_path=base_model_path,
        lora_adapter_path=lora_adapter_path,
        use_context=use_context,
        top_k_sources=top_k_sources
    )
    
    pipeline = RAGInferencePipeline(
        inference_module=inference_module,
        retrieval_results_path=retrieval_results_path,
        test_data_path=test_data_path,
        output_path=output_path
    )
    
    return pipeline
