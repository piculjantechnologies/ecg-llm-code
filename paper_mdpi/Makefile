# MDPI version of the manuscript (template.tex) and of its Supplementary Materials (supplement.tex), in the MDPI
# LaTeX template (Definitions/). The earlier article-class version is in ../paper.
# Definitions/ holds MDPI's class and style files and is not part of the repository: copy it from the MDPI LaTeX
# template.
#
#   make         build template.pdf and supplement.pdf
#   make sync    copy the generated numbers, tables and figures again from ../paper
#                (after:  cd .. && python analysis/results.py && python analysis/posthoc.py && python analysis/repeat.py && python analysis/recalibration.py && python analysis/reference.py && python analysis/printed.py && python analysis/rhythm.py && python analysis/single_lead.py && python analysis/si.py && python analysis/figures.py)
#   make zip     write ../paper_mdpi.zip with the sources, for upload to Overleaf or to the journal
#   make clean   remove the build files
#
# Overleaf and MDPI compile template.tex and supplement.tex with pdfLaTeX. Here pdflatex + bibtex are used if
# installed, otherwise Tectonic (conda create -n tex -c conda-forge tectonic, then: conda run -n tex make).
# Tectonic cannot convert the EPS logo that the class prints on the first page of the manuscript, so it compiles
# template_tectonic.tex, which reads template.tex and takes the logo from Definitions/logo-mdpi.pdf, a PDF copy of
# Definitions/logo-mdpi.eps made with Ghostscript (gs -dEPSCrop -sDEVICE=pdfwrite). Neither file is needed with pdfLaTeX.
PDFLATEX := $(shell command -v pdflatex 2>/dev/null)
TECTONIC := $(shell command -v tectonic 2>/dev/null)
# The Supplementary Materials have no reference list of their own (MDPI does not allow one): their citations show the
# numbers of the manuscript's reference list. $(CITATIONS) holds the manuscript's citation data for them (the \bibcite
# lines of its .aux file) and is written again after every build of template.pdf.
CITATIONS := generated/manuscript_citations.tex
AUX := $(if $(PDFLATEX),template.aux,template_tectonic.aux)
COMMON := refs.bib $(filter-out $(CITATIONS),$(wildcard generated/*)) figures/* Definitions/*
SOURCES := template.tex supplement.tex refs.bib Definitions figures generated

all: template.pdf supplement.pdf

template.pdf: template.tex template_tectonic.tex $(COMMON)
ifneq ($(PDFLATEX),)
	pdflatex -interaction=nonstopmode template && bibtex template && \
	pdflatex -interaction=nonstopmode template && pdflatex -interaction=nonstopmode template
else ifneq ($(TECTONIC),)
	tectonic --keep-intermediates --keep-logs template_tectonic.tex
	mv template_tectonic.pdf template.pdf
else
	@echo "No LaTeX engine found. Either install TeX Live (sudo apt install texlive-full)"
	@echo "or Tectonic without sudo: conda create -n tex -c conda-forge tectonic, then: conda run -n tex make"
	@exit 1
endif

$(CITATIONS): template.pdf
	{ printf '%s\n' '% The \bibcite lines of the .aux file of the manuscript: the citation data of every reference in its reference list,' \
	  '% read by supplement.tex. Written by make after each build of template.pdf; do not edit by hand.'; \
	  grep '^\\bibcite' $(AUX); } > $@

supplement.pdf: supplement.tex $(CITATIONS) $(COMMON)
ifneq ($(PDFLATEX),)
	pdflatex -interaction=nonstopmode supplement && pdflatex -interaction=nonstopmode supplement && \
	pdflatex -interaction=nonstopmode supplement
else ifneq ($(TECTONIC),)
	tectonic --keep-intermediates --keep-logs supplement.tex
else
	@echo "No LaTeX engine found (see the top of this Makefile)."
	@exit 1
endif

# generated/ and figures/ are copies of the analysis output in ../paper (except $(CITATIONS), see above). In the
# table macros of posthoc.tex, two things are adapted to the MDPI style: captions do not start with a bold title, and
# the Supplementary Materials are cited as "Table S3", not "Supplementary Table 3".
sync:
	cp ../paper/figures/*.pdf figures/
	cp ../paper/generated/*.tex generated/
	sed -e 's/\\caption{\\textbf{\([^{}]*\)}/\\caption{\1/' -e 's/Supplementary Table~\\ref/Table~\\ref/g' \
	  ../paper/generated/posthoc.tex > generated/posthoc.tex

# The sources only, with template.tex at the top level, as Overleaf expects.
zip:
	rm -f ../paper_mdpi.zip
	zip -r -q ../paper_mdpi.zip $(SOURCES) -x 'Definitions/logo-mdpi.pdf'
	@unzip -l ../paper_mdpi.zip | tail -1

# No brace expansion here: make runs recipes with /bin/sh, which is dash on Debian and Ubuntu.
clean:
	rm -f $(foreach doc,template template_tectonic supplement,$(addprefix $(doc).,aux bbl blg log out toc xdv))
	rm -f template.pdf template_tectonic.pdf supplement.pdf

.PHONY: all sync zip clean
.DELETE_ON_ERROR:
