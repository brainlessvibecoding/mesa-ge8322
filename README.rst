Unofficial: Mesa for the PowerVR GE8322
=======================================

This is not the Mesa project, and the Mesa developers do not support it. Branch
``c01`` is Mesa main at ``3aa062edcdf`` (2026-11-21) with 76 commits that run
Mesa's open-source PowerVR driver on the Imagination GE8322 of the Unisoc
SC9863A, the GPU of the Nokia C01 Plus phone, on 32-bit ARM with musl (Alpine
Linux). On that phone this tree gives Vulkan 1.3, and through Zink OpenGL 4.0
and OpenGL ES 3.2. The GPU needs Imagination's firmware, which is not here.

The commits were written with an AI coding assistant, and each says so in its
trailers. The PowerVR driver's maintainers take no LLM-generated code
(``src/imagination/README.md``), so these commits are kept here rather than
sent to Mesa. Please do not report problems with this branch to Mesa: open an
issue in this repository instead.

The licences are Mesa's (``docs/license.rst``).

`Mesa <https://mesa3d.org>`_ - The 3D Graphics Library
======================================================


Source
------

This repository lives at https://gitlab.freedesktop.org/mesa/mesa.
Other repositories are likely forks, and code found there is not supported.


Build & install
---------------

You can find more information in our documentation (`docs/install.rst
<https://docs.mesa3d.org/install.html>`_), but the recommended way is to use
Meson (`docs/meson.rst <https://docs.mesa3d.org/meson.html>`_):

.. code-block:: sh

  $ meson setup build
  $ ninja -C build/
  $ sudo ninja -C build/ install

Support
-------

Many Mesa devs hang on IRC; if you're not sure which channel is
appropriate, you should ask your question on `OFTC's #dri-devel
<irc://irc.oftc.net/dri-devel>`_, someone will redirect you if
necessary.
Remember that not everyone is in the same timezone as you, so it might
take a while before someone qualified sees your question.
To figure out who you're talking to, or which nick to ping for your
question, check out `Who's Who on IRC
<https://dri.freedesktop.org/wiki/WhosWho/>`_.

The next best option is to ask your question in an email to the
mailing lists: `mesa-dev\@lists.freedesktop.org
<https://lists.freedesktop.org/mailman/listinfo/mesa-dev>`_


Bug reports
-----------

If you think something isn't working properly, please file a bug report
(`docs/bugs.rst <https://docs.mesa3d.org/bugs.html>`_).


Contributing
------------

Contributions are welcome, and step-by-step instructions can be found in our
documentation (`docs/submittingpatches.rst
<https://docs.mesa3d.org/submittingpatches.html>`_).

Note that Mesa uses gitlab for patches submission, review and discussions.
