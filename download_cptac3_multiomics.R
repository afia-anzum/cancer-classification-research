if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager", repos = "https://cloud.r-project.org")
if (!requireNamespace("TCGAbiolinks", quietly = TRUE))
    BiocManager::install("TCGAbiolinks", ask = FALSE, update = FALSE)
if (!requireNamespace("SummarizedExperiment", quietly = TRUE))
    BiocManager::install("SummarizedExperiment", ask = FALSE, update = FALSE)

library(TCGAbiolinks)
library(SummarizedExperiment)

# ১. mRNA (Gene Expression Quantification)
q_mrna <- GDCquery(
    project = "CPTAC-3",
    data.category = "Transcriptome Profiling",
    data.type = "Gene Expression Quantification",
    workflow.type = "STAR - Counts"
)
GDCdownload(q_mrna)
d_mrna <- GDCprepare(q_mrna)
write.csv(t(assay(d_mrna)), "cptac3_mrna.csv")

# ২. miRNA (miRNA Expression Quantification)
q_mirna <- GDCquery(
    project = "CPTAC-3",
    data.category = "Transcriptome Profiling",
    data.type = "miRNA Expression Quantification"
)
GDCdownload(q_mirna)
d_mirna <- GDCprepare(q_mirna)
write.csv(d_mirna, "cptac3_mirna.csv")

# ৩. DNA Methylation (Methylation Beta Value)
q_meth <- GDCquery(
    project = "CPTAC-3",
    data.category = "DNA Methylation",
    data.type = "Methylation Beta Value",
    platform = "Illumina Human Methylation 450"
)
GDCdownload(q_meth)
d_meth <- GDCprepare(q_meth)
write.csv(t(assay(d_meth)), "cptac3_meth.csv")

cat("Downloaded CPTAC-3 mRNA, miRNA, and Methylation files!\n")
