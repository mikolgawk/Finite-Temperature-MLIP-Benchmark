"""Keep the original vector overview on each page and add new panel plots.

Use PyMuPDF 1.26.5 after calling plot_panels.py. The RDF script renders its own overview. The final archive preserves the Overleaf paths.
"""
from pathlib import Path
import argparse
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
import fitz

OUT=Path(__file__).resolve().parents[1]
DEST=OUT/"figs_v2_torchsim"
FIGURES = {
    "rdf": ("rdf_accelerated/fig_3.pdf", 351, "Fig. 3   Radial distribution functions"),
    "pressure_4": ("pressure_accelerated/figure_4.pdf",260,"Fig. 4   Pressure MAE"),
    "vdos": ("vdos_accelerated/figure_5.pdf",246,"Fig. 5   Vibrational density of states"),
    "rdf_s4": ("rdf_accelerated/figure_SI_4.pdf",None,"Fig. S4   Pt3Co radial distribution functions"),
    "pressure_si": ("pressure_accelerated/figure_SI_6.pdf",249,"Fig. S7   Pressure histogram error"),
}


def header_samples(page, box):
    return page.get_pixmap(clip=box, matrix=fitz.Matrix(2,2)).samples


def assemble(kind, temporary_folder):
    name,cut,title=FIGURES[kind]
    src=OUT/"originals"/name
    dest=DEST/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    doc=fitz.open(src)
    page=doc[0]
    w,h=page.rect.width,page.rect.height
    if cut is not None:
        overview=fitz.Rect(0,0,w,cut)
        original=header_samples(page,overview)
    if kind in ("rdf", "rdf_s4"):
        shutil.copyfile(temporary_folder/(kind+".pdf"),dest)
    else:
        # Remove all lower data, including obsolete legend text. Never rasterise.
        page.add_redact_annot(fitz.Rect(-10,cut+.1,w+10,h+10),fill=None)
        page.apply_redactions(images=2,graphics=2,text=0)
        assert "Reference" not in page.get_text()
        assert max(q["rect"].y1 for q in page.get_drawings())<cut
        layer=fitz.open(temporary_folder/(kind+".pdf"))
        assert abs(layer[0].rect.width-w)<.001 and abs(layer[0].rect.height-h)<.001
        page.show_pdf_page(page.rect,layer,0,keep_proportion=False)
        doc.set_metadata({"title":title,"creator":"Matplotlib with PyMuPDF"})
        doc.save(dest,garbage=4,deflate=True)
    final=fitz.open(dest)
    new=final[0]
    if cut is not None:
        assert header_samples(new,overview)==original
    assert abs(new.rect.width-w)<.0002 and abs(new.rect.height-h)<.0002
    assert not new.get_images()
    txt=new.get_text()
    for word in ("Reference","Best","Worst"):
        assert txt.splitlines().count(word)==1,(name,word)
    assert txt.count("Tier mean")== {"rdf":24, "vdos":24, "rdf_s4":4}.get(kind,20)
    new.get_pixmap(matrix=fitz.Matrix(1.65,1.65)).save(temporary_folder/(kind+".png"))
    print(name,"verified dimensions and annotations")


def package():
    doc=fitz.open()
    contents=[]
    with ZipFile(OUT/"panels_overleaf.zip","w",compression=ZIP_DEFLATED) as archive:
        for name,_,title in FIGURES.values():
            one=fitz.open(DEST/name)
            doc.insert_pdf(one)
            contents.append([1,title,len(doc)])
            archive.write(DEST/name,"v2/figs_v2_torchsim/"+name)
    doc.set_toc(contents)
    doc.set_metadata({"title":"RDF, pressure and VDOS panels"})
    doc.save(OUT/"panels.pdf",garbage=4,deflate=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("temporary_folder",type=Path)
    parser.add_argument("figures",nargs="*")
    args=parser.parse_args()
    for kind in (args.figures or FIGURES):
        assemble(kind,args.temporary_folder)
    if not args.figures:
        package()
