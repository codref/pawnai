<script setup lang="ts">
// Passphrase for encrypted notes: set it up once, or unlock with it.
import { computed, ref, watch } from "vue";
import { useNoteKeyStore } from "@/stores/noteKey";
import { errorText } from "@/lib/errors";

const MIN = 8;
const store = useNoteKeyStore();
const pass = ref("");
const again = ref("");
const remember = ref(true);
const busy = ref(false);
const error = ref("");

const setup = computed(() => store.prompt?.mode === "setup");
const open = computed({
  get: () => store.prompt !== null,
  set: (v: boolean) => {
    if (!v) store.cancel();
  },
});
const ready = computed(() => (setup.value ? pass.value.length >= MIN && pass.value === again.value : pass.value.length > 0));

watch(open, () => {
  pass.value = "";
  again.value = "";
  error.value = "";
  remember.value = true;
});

async function submit(): Promise<void> {
  if (!ready.value || busy.value) return;
  busy.value = true;
  error.value = "";
  try {
    error.value = (await store.submit(pass.value, remember.value)) ?? "";
  } catch (e) {
    error.value = errorText(e);
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <q-dialog v-model="open">
    <q-card style="width: min(440px, 94vw)">
      <q-form @submit.prevent="submit">
        <q-card-section class="q-pb-sm">
          <div class="text-h6">{{ setup ? "Set a passphrase" : "Unlock encrypted notes" }}</div>
          <div v-if="setup" class="text-body2 q-mt-sm">
            One passphrase opens all your encrypted notes. It never leaves this browser, so
            <b>nobody can recover it</b>: if you lose it, the notes are lost.
          </div>
        </q-card-section>
        <q-card-section class="q-gutter-y-sm q-pt-none">
          <q-input
            v-model="pass"
            type="password"
            outlined
            dense
            autofocus
            label="Passphrase"
            :autocomplete="setup ? 'new-password' : 'current-password'"
            :hint="setup ? `At least ${MIN} characters` : undefined"
          />
          <q-input
            v-if="setup"
            v-model="again"
            type="password"
            outlined
            dense
            label="Repeat it"
            autocomplete="new-password"
            :error="again.length > 0 && again !== pass"
            error-message="The two don't match"
          />
          <q-checkbox v-model="remember" dense size="sm" label="Remember on this browser" />
          <div class="text-caption text-muted">
            {{
              remember
                ? "Anyone using this browser profile can open the notes until you choose Lock."
                : "Asked again after a reload."
            }}
          </div>
          <div v-if="error" class="text-negative" role="alert">{{ error }}</div>
        </q-card-section>
        <q-card-actions align="right">
          <q-btn v-close-popup flat no-caps label="Cancel" />
          <q-btn
            type="submit"
            unelevated
            no-caps
            color="primary"
            :label="setup ? 'Set passphrase' : 'Unlock'"
            :disable="!ready"
            :loading="busy"
          />
        </q-card-actions>
      </q-form>
    </q-card>
  </q-dialog>
</template>
