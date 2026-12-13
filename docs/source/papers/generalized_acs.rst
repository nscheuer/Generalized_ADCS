Generalized Attitude Control for Small Spacecraft
=================================================

Patrick McKeen\ :sup:`1`, Niclas Scheuer\ :sup:`2`, Kerri Cahoy\ :sup:`1`

:sup:`1` Massachusetts Institute of Technology ·
:sup:`2` ETH Zürich

Paper **SSC26-P2-54**, Poster Session 2, 40th Annual Small Satellite
Conference, Salt Lake City, Utah, August 24, 2026.

.. note::

   This paper describes the 0.2.x ``ADCS`` package, which is on PyPI as
   `generalized-adcs <https://pypi.org/project/generalized-adcs/>`__. Its
   documentation is the `0.2.2 documentation
   <https://nscheuer.github.io/Generalized_ADCS/v0.2.2/index.html>`__ and its
   code is the `v0.2.2 tag
   <https://github.com/nscheuer/Generalized_ADCS/tree/v0.2.2>`__.
   GenADCS 3.0 does not include the ``PipelineController`` workflow that the
   quickstart notebook below uses, so the notebook installs the 0.2.x package.

Read it
-------

- **Paper and proceedings page** — https://digitalcommons.usu.edu/smallsat/2026/all2026/253/
- **Contact the authors** — mailto:pmckeen@mit.edu

SSC26 resources
---------------

- `Run the quickstart in Google Colab <https://colab.research.google.com/github/nscheuer/Generalized_ADCS/blob/v0.2.2/papers/SSC26_poster/SSC26_quickstart.ipynb>`__
- `Source repository <https://github.com/nscheuer/Generalized_ADCS>`__
- `Contact form <https://formspree.io/f/mkjwqeqy>`__
- `GitHub issues <https://github.com/nscheuer/Generalized_ADCS/issues>`__
- `GitHub discussions <https://github.com/nscheuer/Generalized_ADCS/discussions>`__

Abstract
--------

Published controllers are derived for one actuator set, pointing goal, orbit,
and disturbance model. Porting one means reproducing the paper, validating the
implementation, then changing hardware and mission assumptions together.

Poster
------

:download:`Open or download the Generalized ACS poster (PDF) <../_static/papers/generalized_acs/generalized_acs_poster.pdf>`

.. raw:: html

   <div class="paper-pdf-preview">
     <object
       data="../_static/papers/generalized_acs/generalized_acs_poster.pdf#page=1&amp;view=FitH"
       type="application/pdf"
       aria-label="Preview of the Generalized ACS SmallSat 2026 poster">
       <p>Your browser cannot display the PDF preview.
         <a href="../_static/papers/generalized_acs/generalized_acs_poster.pdf">Open the poster</a>.
       </p>
     </object>
   </div>

Cite it
-------

.. code-block:: bibtex

   @inproceedings{mckeen2026generalized,
     title     = {Generalized Attitude Control for Small Spacecraft},
     author    = {McKeen, Patrick and Scheuer, Niclas and Cahoy, Kerri},
     booktitle = {Proceedings of the 40th Annual Small Satellite Conference},
     number    = {SSC26-P2-54},
     year      = {2026},
     address   = {Salt Lake City, UT},
     url       = {https://digitalcommons.usu.edu/smallsat/2026/all2026/253/},
   }
