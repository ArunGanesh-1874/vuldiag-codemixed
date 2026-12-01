FROM vuldiag:base
RUN pip install --no-cache-dir --no-deps captum==0.7.0 statsmodels==0.14.1 patsy==0.5.6
RUN python -c "import torch, transformers, numpy, scipy, pandas, captum, statsmodels; print('torch', torch.__version__, '| transformers', transformers.__version__, '| numpy', numpy.__version__, '| captum', captum.__version__, '| statsmodels', statsmodels.__version__)"
WORKDIR /workspace/vuldiag
