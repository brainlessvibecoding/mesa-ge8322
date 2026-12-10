/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_end.c
 *
 * \brief PCO shader ending pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"

#include <stdbool.h>

/**
 * \brief Ends a task after the last instruction of a function.
 *
 * \param[in,out] b PCO builder, after the last block of the function.
 * \param[in,out] last_instr The last instruction of the function, if any.
 */
static void end_task(pco_builder *b, pco_instr *last_instr)
{
   if (last_instr && pco_instr_has_end(last_instr)) {
      pco_instr_set_end(last_instr, true);
      return;
   }

   pco_nop(b, .end = true);
}

/**
 * \brief Processes end of shader instruction(s).
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_end(pco_shader *shader)
{
   /* The preamble runs as a task of its own. */
   pco_func *preamble = pco_preamble(shader);
   if (preamble) {
      pco_block *last_block = pco_func_last_block(preamble);
      pco_builder b =
         pco_builder_create(preamble, pco_cursor_after_block(last_block));

      end_task(&b, pco_last_instr(last_block));
   }

   /* TODO: Support for multiple end points. */
   pco_func *entry = pco_entrypoint(shader);
   pco_block *last_block = pco_func_last_block(entry);
   pco_instr *last_instr = pco_last_instr(last_block);

   pco_builder b =
      pco_builder_create(entry, pco_cursor_after_block(last_block));

   if (shader->stage == MESA_SHADER_VERTEX && shader->data.vs.to_gs) {
      /* The outputs went to the common store. Any UVS instruction here locks
       * the geometry data master up when a draw has several geometry shader
       * tasks.
       */
      last_instr = NULL;
   } else if (shader->stage == MESA_SHADER_VERTEX) {
      if (last_instr && last_instr->op == PCO_OP_UVSW_WRITE &&
          pco_instr_has_default_exec(last_instr) &&
          pco_instr_get_rpt(last_instr) == 1) {
         pco_instr *new_last_instr =
            pco_uvsw_write_emit_endtask(&b,
                                        last_instr->src[0],
                                        last_instr->src[1]);
         pco_instr_delete(last_instr);
         last_instr = new_last_instr;
      } else {
         last_instr = pco_uvsw_emit_endtask(&b);
      }
   } else if (shader->stage == MESA_SHADER_GEOMETRY) {
      last_instr = pco_uvsw_endtask(&b);
   } else if (shader->stage == MESA_SHADER_FRAGMENT &&
              !pco_ref_is_null(entry->emc)) {
      /* A fragment task with conditional execution that ends on its last
       * instruction, the pixel output write, leaves samples of some pixels
       * stale or wrong when it runs per sample; ending on a nop does not.
       */
      last_instr = NULL;
   }

   end_task(&b, last_instr);

   return true;
}
