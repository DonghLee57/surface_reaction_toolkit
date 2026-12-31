"""What the examples of ``literature`` compare with, and how much of each source was read.

A value of a source stands in the example that uses it, beside the key it has here.
``READ`` says where the value was seen: in the paper, in its abstract, or in another
document that quotes it.  Nothing here was computed with srxnkit.
"""

from __future__ import annotations

#: a kcal/mol in eV
KCAL = 0.0433641

#: key: (citation, DOI or address, what of it was read)
SOURCES = {
    "sun2013": ("W. Sun, G. Ceder, Surf. Sci. 617, 53 (2013)", "10.1016/j.susc.2013.05.016",
                "title only; the method of cutting slabs, no number used"),
    "goniakowski2008": (("J. Goniakowski, F. Finocchi, C. Noguera, Rep. Prog. Phys. 71, 016501 "
                        "(2008)"), "10.1088/0034-4885/71/1/016501",
                        "title only; the polar classes are derived from the stacking"),
    "boes2019": (("J. R. Boes, O. Mamun, K. Winther, T. Bligaard, J. Phys. Chem. A 123, 2281 "
                 "(2019)"), "10.1021/acs.jpca.9b00311",
                 "abstract; the counts are those the tests of the program assert"),
    "catkit": ("CatKit, catkit/gen/tests/test_examples.py",
               "https://github.com/SUNCAT-Center/CatKit", "the file"),
    "callevallejo2015": ("F. Calle-Vallejo et al., Science 350, 185 (2015)",
                         "10.1126/science.aab3501",
                         "abstract; the numbers are counted on the fcc lattice"),
    "clavier2010": ("H. Clavier, S. P. Nolan, Chem. Commun. 46, 841 (2010)", "10.1039/b922984a",
                    ("abstract; its table of phosphines as quoted in the course notes of "
                    "A. J. Elias, IIT Delhi, CML514 (2018)")),
    "nhc2017": (("Steric properties of N-heterocyclic carbenes, feature article of the group of "
                "S. P. Nolan, Chem. Commun. (2017)"), "https://strathprints.strath.ac.uk/59766/",
                "text of the accepted manuscript"),
    "falivene2019": ("L. Falivene et al., Nat. Chem. 11, 872 (2019)",
                     "10.1038/s41557-019-0319-5", "not read; the definition of the quarters"),
    "kim2026": ("G. Kim, S. Han, Y. Kang, arXiv:2610.22911 (2026)",
                "https://arxiv.org/abs/2610.22911", "abstract and methods"),
    "kayanuma2021": ("M. Kayanuma et al., ACS Omega 6, 26282 (2021)",
                     "10.1021/acsomega.1c03326", "the paper"),
    "goldstein2008": (("D. N. Goldstein, J. A. McCormick, S. M. George, J. Phys. Chem. C 112, "
                      "19530 (2008)"), "10.1021/jp804296a", "abstract"),
    "rose2010": ("M. Rose et al., ACS Appl. Mater. Interfaces 2, 347 (2010)",
                 "10.1021/am900807a", "abstract"),
    "rodriguez2008": (("J. C. F. Rodriguez-Reyes, A. V. Teplyakov, J. Phys. Chem. C 112, 9695 "
                      "(2008)"), "10.1021/jp800436w", "abstract"),
    "kim2006": ("S. J. Kim et al., Bull. Korean Chem. Soc. 27, 219 (2006)",
                "10.5012/bkcs.2006.27.2.219", "the paper"),
    "tchakoua2023": (("T. Tchakoua, N. Gerrits, E. W. F. Smeets, G. J. Kroes, J. Chem. Theory "
                     "Comput. 19, 245 (2023)"), "10.1021/acs.jctc.2c00824",
                     "the paper, table 2 and the text on each system"),
    "sharada2017": (("S. Mallikarjun Sharada, T. Bligaard, A. C. Luntz, G. J. Kroes, "
                    "J. K. Norskov, J. Phys. Chem. C 121, 19807 (2017)"),
                    "10.1021/acs.jpcc.7b05677", "title only; no number used"),
    "widjaja2002": ("Y. Widjaja, C. B. Musgrave, Appl. Phys. Lett. 80, 3304 (2002)",
                    "10.1063/1.1473237", "abstract"),
    "huang2017": ("L. Huang, B. Han, M. Fan, H. Cheng, RSC Adv. 7, 22672 (2017)",
                  "10.1039/C7RA02301D", "abstract; no number used"),
    "dipas2014": (("Initial surface reaction of di-isopropylaminosilane on a fully "
                  "hydroxyl-terminated Si (001) surface, J. Nanosci. Nanotechnol. (2014)"),
                  "10.1166/jnn.2014.9474", "abstract"),
    "smardon2005": ("R. D. Smardon, G. P. Srivastava, J. Chem. Phys. 123, 174703 (2005)",
                    "10.1063/1.2087347", "abstract; it gives no energies"),
    "kang2001": ("J. K. Kang, C. B. Musgrave, Phys. Rev. B 64, 245330 (2001)",
                 "10.1103/PhysRevB.64.245330", "abstract"),
    "lin2003": ("Lin and Lee, Int. J. Quantum Chem. (2003), on XH4 (X = Si, Ge) on Si(100)",
                "10.1002/qua.10780", "the paper"),
}


def cited(*keys: str) -> str:
    """The sources as a list for ``summary.md``."""
    lines = []
    for key in keys:
        text, at, read = SOURCES[key]
        link = at if at.startswith("http") else f"https://doi.org/{at}"
        lines.append(f"- {text}, <{link}>. Read: {read}.")
    return "\n".join(lines)
