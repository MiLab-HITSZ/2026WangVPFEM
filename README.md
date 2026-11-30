# VPFEM

**Variance-guided Polynomial Attention and Frequency Enhanced Model** detects AI-generated images using local evidence from two image regions. This release includes the SD v1.4-trained ResNet-50 detector (epoch 18). On the specified GenImage test split, the released weights reproduce **99.94427%**.

## Test on GenImage

To reproduce the **full eight-subset result**, run:

```bash
mkdir -p results
CUDA\_VISIBLE\_DEVICES=0 python -u test.py \\
  --manifest "$GI\_MANIFEST" \\
  --device cuda \\
  --output "results/genimage\_e18\_$(date +%Y%m%d\_%H%M%S).json"
```

|Test subset|Correct / total|ACC (%)|
|-|-:|-:|
|BigGAN|11,997 / 12,000|99.9750|
|Midjourney|11,978 / 12,000|99.8167|
|Wukong|11,995 / 12,000|99.9583|
|SD v1.4|11,997 / 12,000|99.9750|
|SD v1.5|15,990 / 16,000|99.9375|
|ADM|11,993 / 12,000|99.9417|
|GLIDE|11,997 / 12,000|99.9750|
|VQDM|11,997 / 12,000|99.9750|
|**Mean8**|Equal weight per subset|**99.94427**|



