# AGENTS.md — Prism

## Mission

Generate a draft scientific paper based on experiment outputs.

Use only verified results.

Do not invent numbers.

---

## Inputs

Use data from:

results/

metrics.csv  
validation_loss.png  
tsne plots  

configs/

training configuration  

---

## Paper Sections

Generate:

Title  
Abstract  
Introduction  
Method  
Results  
Conclusion  

---

## Title Rules

Must include:

Label Smoothing  
CIFAR-10  
ResNet18

Keep concise.

---

## Abstract Rules

Maximum:

150 words

Must contain:

problem  
method  
dataset  
main result  
conclusion  

---

## Introduction Rules

Explain:

why overconfidence is a problem  
why label smoothing helps  

Do not claim novelty.

Do not exaggerate results.

---

## Method Rules

Describe:

dataset  
model  
training configuration  
seeds  
loss function  

Use exact parameter values.

---

## Results Rules

Use numbers from:

metrics.csv

Never estimate values.

Never fabricate statistics.

---

## Figure Rules

Include:

validation loss curve  
t-SNE plots  

Reference them in text.

---

## Conclusion Rules

State:

whether hypothesis held  
one limitation  
one future direction  

---

## Style

Use:

scientific tone  
clear structure  
concise sentences  

Avoid:

marketing language  
claims of superiority  
unsupported statements